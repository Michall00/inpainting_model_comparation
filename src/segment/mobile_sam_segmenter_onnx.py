import cv2
import numpy as np
import onnxruntime as ort
from typing import List


class MobileSAMsegmenterONNX:
    """ONNX-based MobileSAM segmenter.

    Usage:
        seg = MobileSAMsegmenterONNX(encoder_path, decoder_path)
        mask = seg.segment(img_path, [x1, y1, x2, y2])  # uint8 HxW mask (0/255)
    """

    def __init__(self, encoder_path: str = "models/mobile_sam_image_encoder.onnx", decoder_path: str = "models/sam_mask_decoder_single.onnx") -> None:
        self.encoder = ort.InferenceSession(encoder_path)
        encoder_input = self.encoder.get_inputs()[0]
        # If encoder input has 3 dims (H,W,C) it expects HWC image; otherwise CHW batch (1,C,H,W)
        self.encoder_expects_hwc = len(encoder_input.shape) == 3
        # mean/std used by some encoders (when we convert to CHW)
        if not self.encoder_expects_hwc:
            self.pixel_mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
            self.pixel_std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

        self.decoder = ort.InferenceSession(decoder_path)

    def get_image_embedding(self, image: np.ndarray) -> np.ndarray:
        """Run encoder and return image embeddings for the decoder.

        The function mirrors preprocessing used in `segment_onnx_negative_prompt.py`.
        """
        # ensure image size expected by encoder (exported with 1024x1024)
        if image.shape[:2] != (1024, 1024):
            image = cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_LINEAR)

        if self.encoder_expects_hwc:
            img = image.astype(np.float32)
        else:
            img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
            img = (img - self.pixel_mean.reshape(1, 1, 3)) / self.pixel_std.reshape(1, 1, 3)
            img = np.transpose(img, (2, 0, 1))
            img = np.expand_dims(img, 0)

        return self.encoder.run(None, {"input_image": img})[0]

    def segment(self, img_path: str, bbox: List[int]) -> np.ndarray:
        """Return binary mask (uint8, 0/255) for the bbox on the image at img_path.

        bbox should be [x1, y1, x2, y2].
        """
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Image not found: {img_path}")

        # Prepare encoder embedding
        embeddings = self.get_image_embedding(image)

        # Prepare box as two points: top-left and bottom-right
        x1, y1, x2, y2 = bbox
        pts = np.array([[x1, y1], [x2, y2]], np.float32)
        pts = pts[None, :, :]  # (1, 2, 2)

        # Labels used in segment_onnx_negative_prompt: two values (2., 3.) for box prompt
        labels = np.array([2., 3.], np.float32)[None, :]

        low_res_mask = np.zeros((1, 1, 256, 256), np.float32)
        has_mask = np.zeros((1,), np.float32)
        im_size = np.array(image.shape[:2], np.float32)

        inputs = {
            "image_embeddings": embeddings,
            "point_coords": pts,
            "point_labels": labels,
            "mask_input": low_res_mask,
            "has_mask_input": has_mask,
            "orig_im_size": im_size,
        }

        masks, _, _ = self.decoder.run(None, inputs)

        bin_mask = (masks > 0).astype(np.uint8) * 255
        mask = bin_mask[0, 0]
        return mask
