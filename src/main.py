from segment.mobile_sam_segmenter import MobileSAMSegmenter
from inpaint.lama_inpainter import LaMaInpainter
from inpaint.lama_onnx_inpainter import LaMaOnnxInpainter
from pipeline import InpaintingPipeline

def main() -> None:
    img_path = "images/raw/8.png"
    save_path = "images/lama/inpainted9.png"

    segmenter = MobileSAMSegmenter(model_path="models/mobile_sam.pt")
    inpainter_lama = LaMaInpainter(device='cpu')
    inapinter_lama_onnx = LaMaOnnxInpainter(model_path="models/lama_fp32.onnx", device='cpu')

    pipeline = InpaintingPipeline(segmenter, inapinter_lama_onnx)
    pipeline.run(img_path, save_path)

if __name__ == "__main__":
    main()
