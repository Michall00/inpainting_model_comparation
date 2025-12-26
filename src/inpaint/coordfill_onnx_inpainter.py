import numpy as np
import cv2
import onnxruntime as ort
from inpaint.base_inpainter import BaseInpainter

class CoordFillOnnxInpainter(BaseInpainter):
    def __init__(self, model_path: str = "models/coordfill.onnx", device: str = "cpu"):
        """
        Initialize the CoordFill model in ONNX format.
        """
        providers = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)
        
        input_names = [i.name for i in self.session.get_inputs()]
        if "image" not in input_names or "mask" not in input_names:
             raise RuntimeError(f"Model ONNX oczekuje wejść 'image' i 'mask'. Znaleziono: {input_names}")

    def preprocess(self, image: np.ndarray, mask: np.ndarray):
        h_orig, w_orig = image.shape[:2]

        process_size = (512, 512)
        image_resized = cv2.resize(image, process_size, interpolation=cv2.INTER_CUBIC)
        mask_resized = cv2.resize(mask, process_size, interpolation=cv2.INTER_NEAREST)

        image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
        image_norm = image_rgb.astype(np.float32) / 255.0
        image_tensor = np.transpose(image_norm, (2, 0, 1))[None, ...]

        mask_bin = (mask_resized > 0).astype(np.float32)
        mask_inverted = 1.0 - mask_bin
        mask_tensor = mask_inverted[None, None, ...]

        inputs = {
            "image": image_tensor,
            "mask": mask_tensor,
        }
        meta = {"orig_size": (h_orig, w_orig)}
        return inputs, meta

    def infer(self, inputs):
        return self.session.run(["output"], inputs)[0]

    @staticmethod
    def _postprocess(output_tensor: np.ndarray, meta: dict) -> np.ndarray:
        output = output_tensor[0]
        
        output = (output * 0.5 + 0.5).clip(0, 1)
        
        output = np.transpose(output, (1, 2, 0))
        
        output = (output * 255.0).round().astype(np.uint8)
        
        output_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

        orig_h, orig_w = meta["orig_size"]
        return cv2.resize(output_bgr, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        inputs, meta = self.preprocess(image, mask)
        output_tensor = self.infer(inputs)
        return self._postprocess(output_tensor, meta)
