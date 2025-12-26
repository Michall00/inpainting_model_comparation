import cv2
import numpy as np
import onnxruntime as ort
from inpaint.base_inpainter import BaseInpainter

class LaMaOnnxInpainter(BaseInpainter):
    def __init__(self, model_path: str = "models/lama.onnx", device: str = "cpu"):
        providers = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)

    def preprocess(self, image: np.ndarray, mask: np.ndarray):
        original_h, original_w = image.shape[:2]

        image_resized = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)

        image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mask_bin = (mask_resized > 0).astype(np.float32)

        image_nchw = np.transpose(image_rgb, (2, 0, 1))[None, ...]
        mask_nchw = mask_bin[None, None, ...]

        inputs = {
            "image": image_nchw,
            "mask": mask_nchw,
        }

        meta = {"orig_size": (original_h, original_w)}
        return inputs, meta

    def infer(self, inputs):
        return self.session.run(None, inputs)[0][0]

    @staticmethod
    def _postprocess(output: np.ndarray, meta: dict) -> np.ndarray:
        output = np.transpose(output, (1, 2, 0))
        output_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

        original_h, original_w = meta["orig_size"]
        return cv2.resize(output_bgr, (original_w, original_h), interpolation=cv2.INTER_LINEAR)

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        inputs, meta = self.preprocess(image, mask)
        output = self.infer(inputs)
        return self._postprocess(output, meta)
