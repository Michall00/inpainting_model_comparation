from lama_cleaner.model_manager import ModelManager
from lama_cleaner.schema import Config, HDStrategy
from inpaint.base_inpainter import BaseInpainter
import numpy as np
import cv2


class LaMaInpainter(BaseInpainter):
    def __init__(self, device: str = 'cpu') -> None:
        self.model = ModelManager(name='lama', device=device)

    def inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        mask_size = np.sum(mask > 0)
        strategy = HDStrategy.RESIZE if mask_size < 5000 else HDStrategy.CROP
        ldm_steps = 25 if mask_size < 5000 else 50

        config = Config(
            hd_strategy=strategy,
            hd_strategy_crop_margin=64,
            hd_strategy_crop_trigger_size=1600,
            hd_strategy_resize_limit=3200,
            ldm_steps=ldm_steps,
        )

        result = self.model(image, mask, config)
        result = result.astype(np.float32)
        result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        return cv2.convertScaleAbs(result)
