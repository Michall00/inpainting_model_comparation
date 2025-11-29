import cv2
import os
import numpy as np
from utils.mask_drawer import MaskDrawer
from utils.image_utils import preprocess_mask, get_bbox_from_mask
from typing import Protocol


class Segmenter(Protocol):
    def segment(self, img_path: str, bbox: tuple) -> np.ndarray:
        ...


class Inpainter(Protocol):
    def inpaint(self, img: np.ndarray, mask: np.ndarray) -> np.ndarray:
        ...


class InpaintingPipeline:
    def __init__(self, segmenter: Segmenter, inpainter: Inpainter) -> None:
        self.segmenter = segmenter
        self.inpainter = inpainter

    def run(self, img_path: str, save_path: str) -> None:
        img = cv2.imread(img_path)
        drawer = MaskDrawer(img)

        manual_masks = drawer.draw_multiple_masks()

        segmented_masks = []
        for mask in manual_masks:
            bbox = get_bbox_from_mask(mask)
            refined_mask = self.segmenter.segment(img_path, bbox)
            segmented_masks.append(refined_mask)

        combined_mask = np.bitwise_or.reduce(segmented_masks)
        refined_mask = preprocess_mask(combined_mask)

        inpainted_img = self.inpainter.inpaint(img, refined_mask)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, inpainted_img)

        cv2.imshow("Inpainted", inpainted_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
