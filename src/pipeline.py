import cv2
import os
from utils.mask_drawer import MaskDrawer
from utils.image_utils import preprocess_mask, get_bbox_from_mask

class InpaintingPipeline:
    def __init__(self, segmenter, inpainter) -> None:
        self.segmenter = segmenter
        self.inpainter = inpainter

    def run(self, img_path: str, save_path: str) -> None:
        img = cv2.imread(img_path)
        drawer = MaskDrawer(img)
        manual_mask = drawer.draw_mask()

        bbox = get_bbox_from_mask(manual_mask)
        refined_mask = self.segmenter.segment(img_path, bbox)
        refined_mask = preprocess_mask(refined_mask)

        inpainted_img = self.inpainter.inpaint(img, refined_mask)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, inpainted_img)

        cv2.imshow("Inpainted", inpainted_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
