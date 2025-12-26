import numpy as np
import cv2
import torch
import random
import os
from PIL import Image, ImageDraw
from torchvision.transforms import ToTensor, Resize
from inpaint.lama_onnx_inpainter import LaMaOnnxInpainter
from inpaint.migan_onnx_inpainter import MiGanOnnxInpainter
from inpaint.coordfill_onnx_inpainter import CoordFillOnnxInpainter
from inpaint.telea_inpainter import TeleaInpainter
from skimage.metrics import structural_similarity as ssim_metric
import lpips
from torch_fidelity import calculate_metrics
import os
import time
from tqdm import tqdm

lpips_fn_alex = lpips.LPIPS(net="alex")
lpips_fn_alex.eval()

lpips_fn_vgg = lpips.LPIPS(net="vgg")
lpips_fn_vgg.eval()


def setSEED(seed: int | None = None) -> int:
    """Set global random seeds for reproducibility.

    If seed is None, read from environment variable SEED or default to 42.
    Seeds numpy, python's random, and torch (and torch.cuda if available).
    Returns the seed used.
    """
    if seed is None:
        try:
            seed = int(os.environ.get("SEED", "42"))
        except Exception:
            seed = 42

    np.random.seed(seed)
    random.seed(seed)
    torch.manualSEED(seed)
    if torch.cuda.is_available():
        try:
            torch.cuda.manualSEED_all(seed)
        except Exception:
            pass

    return seed


SEED = setSEED()


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    overlay = image.copy()
    red = np.zeros_like(image)
    red[:, :, 2] = 255
    mask_3c = np.stack([mask] * 3, axis=-1) if mask.ndim == 2 else mask
    overlay = np.where(mask_3c > 0, (1 - alpha) * image + alpha * red, image)
    return overlay.astype(np.uint8)


def generate_random_mask(image_size: tuple[int, int]) -> np.ndarray:
    width, height = image_size
    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)
    for _ in range(np.random.randint(1, 5)):
        x1, y1 = np.random.randint(0, width // 2), np.random.randint(0, height // 2)
        x2 = x1 + np.random.randint(30, width // 3)
        y2 = y1 + np.random.randint(30, height // 3)
        draw.rectangle([x1, y1, x2, y2], fill=255)
    return np.array(mask)

def psnr(original: torch.Tensor, reconstructed: torch.Tensor) -> float:
    mse = torch.mean((original - reconstructed) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(torch.tensor(1.0) / torch.sqrt(mse))


def compute_fid(real_dir: str, model_dirs: dict[str, str]) -> dict[str, float]:
    fid_scores = {}
    for model_name, gen_dir in model_dirs.items():
        print(f"\n Calculate FID for {model_name}...")
        try:
            metrics = calculate_metrics(
                input1=real_dir,
                input2=gen_dir,
                fid=True,
                cuda=False
            )
            fid_scores[model_name] = metrics["frechet_inception_distance"]
        except Exception as e:
            print(f"Error FID for {model_name}: {e}")
            fid_scores[model_name] = None
    return fid_scores


def compare_models_on_random_masks(
    image_path: str,
    num_masks: int = 3,
    size: int = 256,
    save_images: bool = False,
    save_dir: str = "debug_outputs"
) -> dict[str, dict[str, float]]:

    image_name = os.path.splitext(os.path.basename(image_path))[0]
    original_pil = Image.open(image_path).convert("RGB")
    transform = Resize((size, size))
    original_pil = transform(original_pil)

    original_np = cv2.cvtColor(np.array(original_pil), cv2.COLOR_RGB2BGR)
    original_tensor = ToTensor()(original_pil)
    original_lpips = original_tensor.unsqueeze(0) * 2 - 1

    models = {
        "lama_fp16": LaMaOnnxInpainter("models/lama_mixed_fp16.onnx", device="cpu"),
        "lama_fp32": LaMaOnnxInpainter("models/lama_fp32.onnx", device="cpu"),     # "lama_int8": LaMaOnnxInpainter("models/lama_fp32_simp_quant.onnx", device="cpu"),
        "migan_fp16": MiGanOnnxInpainter("models/migan_mixed_fp16.onnx", device="cpu"),
        "migan_simp": MiGanOnnxInpainter("models/migan_simp.onnx", device="cpu"),
        "migan_int8_dynamic": MiGanOnnxInpainter("models/migan_int8_quant_dynamic.onnx", device="cpu"),
        "migan_int8_static": MiGanOnnxInpainter("models/migan_quant_static_minmax.onnx", device="cpu"),
        "coordfill": CoordFillOnnxInpainter("models/coordfill.onnx", device="cpu"),
        "coordfill_fp16": CoordFillOnnxInpainter("models/coordfill_mixed_fp16.onnx", device="cpu"),
        "coordfill_int8_dynamic": CoordFillOnnxInpainter("models/coordfill_int8_static.onnx", device="cpu"),
        "telea": TeleaInpainter(),
    }

    print("Models initialized.")

    scores: dict[str, dict[str, list]] = {
        name: {"psnr": [], "ssim": [], "lpips_alex": [], "lpips_vgg": [], "inference_time": []} for name in models
    }

    for i in range(num_masks):
        mask_np = generate_random_mask(original_pil.size)

        for name, model in models.items():
            try:
                print("Inpainting with model:", name)
                start_time = time.perf_counter()
                result = model.inpaint(original_np, mask_np)
                elapsed = time.perf_counter() - start_time

                inference_time = None
                if isinstance(result, tuple) and len(result) >= 2 and isinstance(result[1], (int, float, np.floating)):
                    result_bgr = result[0]
                    inference_time = float(result[1])
                elif isinstance(result, tuple):
                    result_bgr = result[0]
                    inference_time = elapsed
                else:
                    result_bgr = result
                    inference_time = elapsed

                result_rgb = cv2.cvtColor(result_bgr, cv2.COLOR_BGR2RGB)
                result_tensor = torch.from_numpy(result_rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
                result_lpips = result_tensor.unsqueeze(0) * 2 - 1

                psnr_val = psnr(original_tensor, result_tensor)
                ssim_val = ssim_metric(
                    original_tensor.permute(1, 2, 0).numpy(),
                    result_tensor.permute(1, 2, 0).numpy(),
                    channel_axis=2,
                    data_range=1.0
                )
                lpips_alex_val = lpips_fn_alex(original_lpips, result_lpips).item()
                lpips_vgg_val = lpips_fn_vgg(original_lpips, result_lpips).item()

                scores[name]["psnr"].append(float(psnr_val) if hasattr(psnr_val, 'item') else float(psnr_val))
                scores[name]["ssim"].append(float(ssim_val))
                scores[name]["lpips_alex"].append(float(lpips_alex_val))
                scores[name]["lpips_vgg"].append(float(lpips_vgg_val))
                if inference_time is not None:
                    scores[name]["inference_time"].append(float(inference_time))

                if save_images:
                    model_dir = os.path.join(save_dir, name)
                    os.makedirs(model_dir, exist_ok=True)
                    out_filename = f"{image_name}_mask{i}.png"
                    overlay_filename = f"{image_name}_mask{i}_overlay.png"

                    cv2.imwrite(os.path.join(model_dir, out_filename), result_bgr)

                print(f"Inpainting with model: {name}, done.")
            except Exception as e:
                print(f"Error in model {name} on mask {i}: {e}")
            
        if save_images:
            masked_dir = os.path.join(save_dir, 'masked')
            os.makedirs(masked_dir, exist_ok=True)
            overlay_filename = f"{image_name}_mask{i}_overlay.png"

            overlay = overlay_mask(original_np, mask_np)
            cv2.imwrite(os.path.join(masked_dir, overlay_filename), overlay)

    def safe_avg(lst: list[float]) -> float | None:
        values = [v for v in lst if v is not None]
        return sum(values) / len(values) if values else None

    return {
        name: {
            "psnr": safe_avg(v["psnr"]),
            "ssim": safe_avg(v["ssim"]),
            "lpips_alex": safe_avg(v["lpips_alex"]),
            "lpips_vgg": safe_avg(v["lpips_vgg"]),
            "inference_time": safe_avg(v["inference_time"]),
        }
        for name, v in scores.items()
    }


def compare_models_on_folder(folder_path: str, num_masks: int = 3, max_images: int = None, save_images: bool = False) -> None:
    image_files = [
        f for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in {".jpg", ".jpeg", ".png"}
    ]
    if max_images:
        image_files = image_files[:max_images]

    all_scores: dict[str, dict[str, list[float]]] = {}
    def avg_or_none(values: list[float]) -> float | None:
        filtered = [v for v in values if v is not None]
        return sum(filtered) / len(filtered) if filtered else None

    for i, filename in enumerate(tqdm(image_files), 1):
        path = os.path.join(folder_path, filename)
        try:
            print(f"\nProcessing image: {filename}")
            scores = compare_models_on_random_masks(path, num_masks=num_masks, save_images=save_images)
            print(f"Scores for {filename}:")
            for model_name, metric_dict in scores.items():
                for metric_name, value in metric_dict.items():
                    all_scores.setdefault(model_name, {}).setdefault(metric_name, []).append(value)
        except Exception as e:
            print(f"Error processing {filename}: {e}")

        if i % 10 == 0:
            print(f"\nProcessed {i} images:")
            for model_name, metric_dict in all_scores.items():
                print(f"\n{model_name} over {i} images:")
                for metric_name, values in metric_dict.items():
                    avg = avg_or_none(values)
                    if avg is None:
                        print(f"  {metric_name.upper()}: N/A")
                    else:
                        print(f"  {metric_name.upper()}: {avg:.4f}")


    print("\n=== FINAL AVERAGE METRICS ===")
    for model_name, metric_dict in all_scores.items():
        # determine count from any non-empty metric list
        counts = [len(v) for v in metric_dict.values() if v]
        total_images = counts[0] if counts else 0
        print(f"\n{model_name} over {total_images} images:")
        for metric_name, values in metric_dict.items():
            if not values:
                print(f"  {metric_name.upper()}: N/A")
                continue
            avg = avg_or_none(values)
            if avg is None:
                print(f"  {metric_name.upper()}: N/A")
            else:
                print(f"  {metric_name.upper()}: {avg:.4f}")
    
    if save_images:
        print("\n=== CALCULATING FID ===")
        model_dirs = {
            model_name: os.path.join("debug_outputs", model_name)
            for model_name in all_scores
        }
        fid_scores = compute_fid(real_dir=folder_path, model_dirs=model_dirs)
        for model_name, fid in fid_scores.items():
            if fid is not None:
                print(f"FID ({model_name}): {fid:.2f}")
            else:
                print(f"FID ({model_name}): ERROR")


if __name__ == "__main__":
    compare_models_on_folder("data/benchmark_images", num_masks=1, max_images=100, save_images=True)
