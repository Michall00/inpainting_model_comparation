from abc import ABC, abstractmethod
import numpy as np

class BaseInpainter(ABC):
    @abstractmethod
    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Apply inpainting on the given image using the provided mask.

        Args:
            image (np.ndarray): Input image (H, W, 3) in BGR format.
            mask (np.ndarray): Binary mask (H, W), where 1 = region to inpaint.

        Returns:
            np.ndarray: Inpainted image (H, W, 3) in BGR format.
        """
        pass
