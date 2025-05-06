from ultralytics import SAM
import numpy as np
import torch
import cv2

class MobileSAMSegmenter:
    def __init__(self, model_path: str = 'models/mobile_sam.pt') -> None:
        self.model = SAM(model_path)

    def segment(self, img_path: str, bbox: list[int]) -> np.ndarray:
        results = self.model.predict(img_path, bboxes=[bbox])

        if not results or not hasattr(results[0], 'masks') or results[0].masks is None:
            raise ValueError("No mask found by MobileSAM.")

        mask = results[0].masks.data[0].cpu().numpy()
        return (mask > 0).astype(np.uint8) * 255
