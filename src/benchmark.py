import numpy as np
import cv2
import torch
from PIL import Image, ImageDraw
from torchvision.transforms import ToTensor, Resize
from inpaint.lama_onnx_inpainter import LaMaOnnxInpainter
from inpaint.migan_onnx_inpainter import MiGanOnnxInpainter
from skimage.metrics import structural_similarity as ssim_metric
import lpips
import os
from tqdm import tqdm

lpips_fn = lpips.LPIPS(net="alex")
lpips_fn.eval()


def overlay_mask(image: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    overlay = image.copy()
    red = np.zeros_like(image)
    red[:, :, 2] = 255  # czerwony kanał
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
        "lama_fp32": LaMaOnnxInpainter("models/lama_fp32.onnx", device="cpu"),
        "lama_sim": LaMaOnnxInpainter("models/lama_sim.onnx", device="cpu"),
        "migan": MiGanOnnxInpainter("models/migan.onnx", device="cpu"),
    }

    scores: dict[str, dict[str, list]] = {
        name: {"psnr": [], "ssim": [], "lpips": []} for name in models
    }

    for i in range(num_masks):
        mask_np = generate_random_mask(original_pil.size)

        for name, model in models.items():
            try:
                result_bgr = model.inpaint(original_np, mask_np)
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
                lpips_val = lpips_fn(original_lpips, result_lpips).item()

                scores[name]["psnr"].append(psnr_val)
                scores[name]["ssim"].append(ssim_val)
                scores[name]["lpips"].append(lpips_val)

                if save_images:
                    model_dir = os.path.join(save_dir, name)
                    os.makedirs(model_dir, exist_ok=True)
                    out_filename = f"{image_name}_mask{i}.png"
                    overlay_filename = f"{image_name}_mask{i}_overlay.png"

                    # Save inpainted result
                    cv2.imwrite(os.path.join(model_dir, out_filename), result_bgr)

            except Exception as e:
                print(f"Error in model {name} on mask {i}: {e}")
            
        if save_images:
            masked_dir = os.path.join(save_dir, 'masked')
            os.makedirs(masked_dir, exist_ok=True)
            overlay_filename = f"{image_name}_mask{i}_overlay.png"

            # Save image with overlaid mask
            overlay = overlay_mask(original_np, mask_np)
            cv2.imwrite(os.path.join(masked_dir, overlay_filename), overlay)

    return {
        name: {
            "psnr": sum(v["psnr"]) / len(v["psnr"]),
            "ssim": sum(v["ssim"]) / len(v["ssim"]),
            "lpips": sum(v["lpips"]) / len(v["lpips"]),
        }
        for name, v in scores.items()
        if v["psnr"]
    }


def compare_models_on_folder(folder_path: str, num_masks: int = 3, max_images: int = None, save_images: bool = False) -> None:
    image_files = [
        f for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in {".jpg", ".jpeg", ".png"}
    ]
    if max_images:
        image_files = image_files[:max_images]

    all_scores: dict[str, dict[str, list[float]]] = {}

    for i, filename in enumerate(tqdm(image_files), 1):
        path = os.path.join(folder_path, filename)
        try:
            image = Image.open(path)
            scores = compare_models_on_random_masks(path, num_masks=num_masks, save_images=save_images)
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
                    avg = sum(values) / len(values)
                    print(f"  {metric_name.upper()}: {avg:.4f}")


    print("\n=== FINAL AVERAGE METRICS ===")
    for model_name, metric_dict in all_scores.items():
        print(f"\n{model_name} over {len(next(iter(metric_dict.values())))} images:")
        for metric_name, values in metric_dict.items():
            avg = sum(values) / len(values)
            print(f"  {metric_name.upper()}: {avg:.4f}")


if __name__ == "__main__":
    compare_models_on_folder("data/benchmark_images", num_masks=1, max_images=2, save_images=True)
