import os
import numpy as np
from PIL import Image
import glob
import onnx
from onnxruntime.quantization import (
    quantize_static, 
    QuantType, 
    CalibrationDataReader, 
    QuantFormat, 
    CalibrationMethod,
    quant_pre_process
)

class RealImageDataReader(CalibrationDataReader):
    def __init__(self, image_folder, height=512, width=512, limit=10):
        self.image_folder = image_folder
        self.height = height
        self.width = width
        
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        self.image_files = []
        for ext in extensions:
            self.image_files.extend(glob.glob(os.path.join(image_folder, ext)))
        
        self.image_files = self.image_files[:limit] 
        print(f"DataReader: Loaded {len(self.image_files)} files.")

        if not self.image_files:
            raise ValueError(f"No images found in {image_folder}")

        self.enum_data = iter(self.image_files)

    def _preprocess_image(self, image_path):
        img = Image.open(image_path).convert('RGB')
        img = img.resize((self.width, self.height), Image.BILINEAR)
        img_data = np.array(img).astype(np.uint8)
        img_data = img_data.transpose(2, 0, 1) # CHW
        img_data = np.expand_dims(img_data, axis=0) # Batch
        return img_data

    def _generate_mask(self):
        # Generate a simple square mask in the center
        mask = np.zeros((1, 1, self.height, self.width), dtype=np.uint8)
        mid = self.height // 2
        mask[:, :, mid-50:mid+50, mid-50:mid+50] = 255
        return mask

    def get_next(self):
        try:
            image_path = next(self.enum_data)
            return {
                'image': self._preprocess_image(image_path),
                'mask': self._generate_mask()
            }
        except StopIteration:
            return None

def run_safe_quantization(model_fp32, data_folder):
    print("\n--- STEP 1: Prepare model ---")

    shaped_model_path = model_fp32.replace(".onnx", "_shaped.onnx")
    preprocessed_model_path = model_fp32.replace(".onnx", "_prep.onnx")

    print("   -> Running shape inference (onnx.shape_inference)...")
    onnx.shape_inference.infer_shapes_path(model_fp32, shaped_model_path)

    model_to_quantize = shaped_model_path

    print("   -> Attempting pre-processing (quant_pre_process)...")
    try:
        quant_pre_process(
            shaped_model_path,
            preprocessed_model_path,
            skip_symbolic_shape=True
        )
        print("      Pre-processing succeeded.")
        model_to_quantize = preprocessed_model_path
    except Exception as e:
        print(f"      Warning: Pre-processing failed ({e}).")
        print("      Skipping pre-processing and using the shaped model.")

    print(f"\n---  (Using model: {model_to_quantize}) ---")
    model_quant = model_fp32.replace(".onnx", "_int8_quant_static.onnx")

    dr = RealImageDataReader(data_folder, height=512, width=512, limit=50)

    try:
        quantize_static(
            model_input=model_to_quantize,
            model_output=model_quant,
            calibration_data_reader=dr,
            quant_format=QuantFormat.QDQ,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            extra_options={'ActivationSymmetric': False, 'WeightSymmetric': True}
        )
        print(f"Quantization completed, saved: {model_quant}")
    except Exception as e:
        print(f"Quantization error: {e}")

    if os.path.exists(shaped_model_path):
        os.remove(shaped_model_path)
    if os.path.exists(preprocessed_model_path) and model_to_quantize != preprocessed_model_path:
        os.remove(preprocessed_model_path)

if __name__ == "__main__":
    MODEL = "models/migan.onnx"
    DATA = "data/static_quant_calibration_data"
    
    if os.path.exists(MODEL) and os.path.exists(DATA):
        run_safe_quantization(MODEL, DATA)
    else:
        print("Check paths and models")