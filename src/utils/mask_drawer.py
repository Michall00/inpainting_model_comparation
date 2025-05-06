import cv2
import numpy as np

class MaskDrawer:
    def __init__(self, image: np.ndarray, marker_size: int = 10) -> None:
        self.image = image
        self.mask = np.zeros(image.shape[:2], dtype=np.uint8)
        self.marker_size = marker_size
        self.drawing = False

    def _draw(self, event: int, x: int, y: int, flags: int, param: None) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            cv2.circle(self.mask, (x, y), self.marker_size, 255, -1)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False

    def draw_mask(self) -> np.ndarray:
        cv2.namedWindow("Draw Mask", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Draw Mask", self.image.shape[1], self.image.shape[0])
        cv2.setMouseCallback("Draw Mask", self._draw)

        while True:
            preview = self.image.copy()
            preview[self.mask > 0] = (0, 0, 255)
            cv2.imshow("Draw Mask", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                break

        cv2.destroyAllWindows()
        return self.mask
