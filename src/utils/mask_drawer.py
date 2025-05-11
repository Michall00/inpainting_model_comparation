import cv2
import numpy as np

class MaskDrawer:
    def __init__(self, image: np.ndarray, marker_size: int = 10) -> None:
        self.image = image
        self.marker_size = marker_size
        self.drawing = False
        self.current_mask = np.zeros(image.shape[:2], dtype=np.uint8)

    def _draw(self, event: int, x: int, y: int, flags: int, param: None) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            cv2.circle(self.current_mask, (x, y), self.marker_size, 255, -1)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False

    def draw_multiple_masks(self) -> list[np.ndarray]:
        cv2.namedWindow("Draw Masks", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Draw Masks", self.image.shape[1], self.image.shape[0])
        cv2.setMouseCallback("Draw Masks", self._draw)

        masks = []

        while True:
            preview = self.image.copy()
            preview[self.current_mask > 0] = (0, 0, 255)
            cv2.imshow("Draw Masks", preview)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('n'):
                if np.any(self.current_mask):
                    masks.append(self.current_mask.copy())
                self.current_mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
            elif key == ord('q') or key == ord('p'):
                if np.any(self.current_mask):
                    masks.append(self.current_mask.copy())
                break

        cv2.destroyAllWindows()
        return masks
