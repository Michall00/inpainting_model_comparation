import cv2
import numpy as np

from inpaint.base_inpainter import BaseInpainter


class TeleaInpainter(BaseInpainter):
    """
    Inpainting using the classic Telea algorithm from OpenCV.
    """

    def __init__(self, radius: float = 3.0) -> None:
        self.radius = float(radius)

    @staticmethod
    def _normalize_mask(mask: np.ndarray) -> np.ndarray:
        if mask.ndim == 3 and mask.shape[2] > 1:
            mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
        mask_bin = (mask > 0).astype(np.uint8) * 255
        return mask_bin

    @staticmethod
    def _normalize_image(image: np.ndarray) -> np.ndarray:
        if image.dtype == np.uint8:
            return image
        return np.clip(image, 0, 255).astype(np.uint8)

    def preprocess(self, image: np.ndarray, mask: np.ndarray):
        """
        Args:
            image: BGR input image with shape (H, W, 3).
            mask: Binary mask with shape (H, W) or (H, W, 3), where non-zero marks holes.
        """
        image_u8 = self._normalize_image(image)
        mask_u8 = self._normalize_mask(mask)
        return (image_u8, mask_u8), {}

    def infer(self, inputs):
        image_u8, mask_u8 = inputs
        return cv2.inpaint(image_u8, mask_u8, self.radius, cv2.INPAINT_TELEA)

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        inputs, _ = self.preprocess(image, mask)
        return self.infer(inputs)
