import numpy as np
import cv2
import onnxruntime as ort
from inpaint.base_inpainter import BaseInpainter

class MiGanOnnxInpainter(BaseInpainter):
    def __init__(self, model_path: str = "models/migan.onnx", device: str = "cpu"):
        providers = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider"]
        self.session = ort.InferenceSession(model_path, providers=providers)

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]

        # Resize to 512x512 (requirement of MI-GAN)
        image_resized = cv2.resize(image, (512, 512), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)

        # Convert to RGB and normalize to [0, 1]
        image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mask_bin = (mask_resized > 0).astype(np.float32)

        # Invert mask (MI-GAN expects 1 = known, 0 = hole)
        mask_bin = 1.0 - mask_bin

        # Add batch and channel dimensions
        image_tensor = np.transpose(image_rgb, (2, 0, 1))[None, ...]  # [1, 3, H, W]
        mask_tensor = mask_bin[None, None, ...]                       # [1, 1, H, W]

        # Run inference
        inputs = {
            "image": (image_tensor * 255).clip(0, 255).astype(np.uint8),
            "mask": (mask_tensor * 255).clip(0, 255).astype(np.uint8),
        }
        output = self.session.run(None, inputs)[0][0]  # [3, H, W]

        # Postprocess: denormalize and convert back to BGR
        output = np.transpose(output, (1, 2, 0))  # [H, W, 3]
        output_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

        # Resize back to original size
        return cv2.resize(output_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
