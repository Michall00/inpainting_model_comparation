import numpy as np
import cv2
import tensorflow as tf
from inpaint.base_inpainter import BaseInpainter

class HiFillTFLiteInpainter(BaseInpainter):
    def __init__(self, model_path: str = "models/hifill.tflite"):
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()

        self.input_image_idx = input_details[0]['index']
        self.input_mask_idx = input_details[1]['index']
        self.output_idx = output_details[0]['index']

        self.input_shape = input_details[0]['shape']  # e.g. [1, 512, 512, 3]

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        size = self.input_shape[1:3]  # (H, W)

        image_resized = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)

        image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        mask_bin = (mask_resized > 0).astype(np.float32)

        image_input = image_rgb[None, ...]  # [1, H, W, 3]
        mask_input = mask_bin[None, ..., None]  # [1, H, W, 1]

        self.interpreter.set_tensor(self.input_image_idx, image_input)
        self.interpreter.set_tensor(self.input_mask_idx, mask_input)

        self.interpreter.invoke()

        output = self.interpreter.get_tensor(self.output_idx)[0]  # [H, W, 3]
        output = (output * 255.0).clip(0, 255).astype(np.uint8)

        output_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
        return cv2.resize(output_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
