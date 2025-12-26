import argparse
import glob
import os
from typing import Iterator, Optional

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)


def _get_input_names(model_path: str) -> list[str]:
    model = onnx.load(model_path)
    return [inp.name for inp in model.graph.input]


class MobileSAMDecoderDataReader(CalibrationDataReader):
    def __init__(
        self,
        image_folder: str,
        encoder_path: str,
        decoder_path: str,
        height: int = 1024,
        width: int = 1024,
        limit: int = 50,
    ) -> None:
        extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        image_files = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(image_folder, ext)))
        self.image_files = image_files[:limit]
        if not self.image_files:
            raise ValueError(f"No images found in {image_folder}")
        self.enum_data: Iterator[str] = iter(self.image_files)
        self.height = height
        self.width = width
        self.encoder = ort.InferenceSession(encoder_path)
        encoder_input = self.encoder.get_inputs()[0]
        self.encoder_input_name = encoder_input.name
        self.encoder_expects_hwc = len(encoder_input.shape) == 3
        if not self.encoder_expects_hwc:
            self.pixel_mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
            self.pixel_std = np.array([58.395, 57.12, 57.375], dtype=np.float32)
        self.decoder_input_names = _get_input_names(decoder_path)
        required = {
            "image_embeddings",
            "point_coords",
            "point_labels",
            "mask_input",
            "has_mask_input",
            "orig_im_size",
        }
        missing = required.difference(self.decoder_input_names)
        if missing:
            raise ValueError(f"Decoder inputs missing required names: {sorted(missing)}")

    def _preprocess_for_encoder(self, image: np.ndarray) -> np.ndarray:
        if self.encoder_expects_hwc:
            return image.astype(np.float32)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        image = (image - self.pixel_mean.reshape(1, 1, 3)) / self.pixel_std.reshape(1, 1, 3)
        image = np.transpose(image, (2, 0, 1))
        return image[None, ...]

    def _create_prompt(self, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        x1 = width * 0.25
        y1 = height * 0.25
        x2 = width * 0.75
        y2 = height * 0.75
        pts = np.array([[x1, y1], [x2, y2]], dtype=np.float32)[None, :, :]
        labels = np.array([2.0, 3.0], dtype=np.float32)[None, :]
        return pts, labels

    def get_next(self) -> Optional[dict]:
        try:
            image_path = next(self.enum_data)
        except StopIteration:
            return None
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        orig_h, orig_w = image.shape[:2]
        if (orig_h, orig_w) != (self.height, self.width):
            image_for_encoder = cv2.resize(
                image, (self.width, self.height), interpolation=cv2.INTER_LINEAR
            )
        else:
            image_for_encoder = image

        encoder_input = self._preprocess_for_encoder(image_for_encoder)
        embeddings = self.encoder.run(None, {self.encoder_input_name: encoder_input})[0]

        point_coords, point_labels = self._create_prompt(orig_h, orig_w)
        low_res_mask = np.zeros((1, 1, 256, 256), dtype=np.float32)
        has_mask = np.zeros((1,), dtype=np.float32)
        orig_im_size = np.array([orig_h, orig_w], dtype=np.float32)

        return {
            "image_embeddings": embeddings,
            "point_coords": point_coords,
            "point_labels": point_labels,
            "mask_input": low_res_mask,
            "has_mask_input": has_mask,
            "orig_im_size": orig_im_size,
        }


def run_safe_quantization(
    model_fp32: str,
    encoder_path: str,
    data_folder: str,
    height: int = 1024,
    width: int = 1024,
    limit: int = 50,
    output_model: Optional[str] = None,
) -> None:
    print("\nStep 1: Prepare model for quantization")
    shaped_model_path = model_fp32.replace(".onnx", "_shaped.onnx")
    preprocessed_model_path = model_fp32.replace(".onnx", "_prep.onnx")

    print("  - Running shape inference...")
    onnx.shape_inference.infer_shapes_path(model_fp32, shaped_model_path)
    model_to_quantize = shaped_model_path

    print("  - Running quant_pre_process...")
    try:
        quant_pre_process(shaped_model_path, preprocessed_model_path, skip_symbolic_shape=True)
        print("    Optimization succeeded.")
        model_to_quantize = preprocessed_model_path
    except Exception as exc:
        print(f"    Optimization skipped: {exc}")

    print(f"\nStep 2: Static quantization (model: {model_to_quantize})")
    if output_model is None:
        base, _ = os.path.splitext(model_fp32)
        output_model = f"{base}_int8_static.onnx"

    dr = MobileSAMDecoderDataReader(
        data_folder, encoder_path, model_fp32, height=height, width=width, limit=limit
    )

    try:
        quantize_static(
            model_input=model_to_quantize,
            model_output=output_model,
            calibration_data_reader=dr,
            quant_format=QuantFormat.QDQ,
            weight_type=QuantType.QInt8,
            activation_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.MinMax,
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )
        print(f"\nQuantized model saved to: {output_model}")
    except Exception as exc:
        print(f"\nQuantization failed: {exc}")
    finally:
        if os.path.exists(shaped_model_path):
            os.remove(shaped_model_path)
        if os.path.exists(preprocessed_model_path) and model_to_quantize != preprocessed_model_path:
            os.remove(preprocessed_model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/decoder_best.onnx")
    parser.add_argument("--encoder", default="models/encoder_best.onnx")
    parser.add_argument("--data", default="data/static_quant_calibration_data")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    if os.path.exists(args.model) and os.path.exists(args.encoder) and os.path.exists(args.data):
        run_safe_quantization(
            model_fp32=args.model,
            encoder_path=args.encoder,
            data_folder=args.data,
            height=args.height,
            width=args.width,
            limit=args.limit,
            output_model=args.output,
        )
    else:
        print("Check model, encoder, and data paths.")
