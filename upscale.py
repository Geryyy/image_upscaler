#!/usr/bin/env python3
import argparse
import os
from pathlib import Path
import math
import logging
import sys

from PIL import Image
import numpy as np

# Lazy imports for optional deps
ESRGAN_IMPORT_ERROR = None
try:
    import torch
    try:
        import torchvision.transforms.functional_tensor  # type: ignore # noqa: F401
    except ModuleNotFoundError:
        # basicsr/realesrgan still import the old torchvision module path.
        import torchvision.transforms._functional_tensor as _functional_tensor

        sys.modules["torchvision.transforms.functional_tensor"] = _functional_tensor

    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan.utils import RealESRGANer
    HAS_ESRGAN = True
except Exception as exc:
    HAS_ESRGAN = False
    ESRGAN_IMPORT_ERROR = exc

# ===== Defaults =====
A3_W = 4961  # px @300dpi (landscape width)
A3_H = 3508  # px @300dpi (landscape height)
MAX_SCALE = 8  # clamp
VALID_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")

# ===== Utils =====
def setup_logger(verbose=False):
    lvl = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(format="%(levelname)s: %(message)s", level=lvl)

def compute_scale(w, h, target_w, target_h, max_scale):
    scale_w = target_w / w
    scale_h = target_h / h
    scale = max(scale_w, scale_h)
    scale = min(scale, max_scale)

    # snap to practical steps
    if scale <= 2:
        return 2
    elif scale <= 4:
        return 4
    elif scale <= 6:
        return 6
    else:
        return 8

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def list_images(inp: Path):
    return [p for p in inp.iterdir() if p.suffix.lower() in VALID_EXT]

def pil_load(path: Path):
    return Image.open(path).convert("RGB")

def pil_save(img: Image.Image, path: Path, fmt: str, dpi: int):
    save_kwargs = {}
    if fmt.lower() in ("jpg", "jpeg"):
        save_kwargs.update({"quality": 95, "subsampling": 0})
    if dpi:
        save_kwargs["dpi"] = (dpi, dpi)
    img.save(path, format=fmt.upper(), **save_kwargs)

# ===== ESRGAN =====
class ESRGANWrapper:
    def __init__(self, weights_path: Path, device_str: str = "auto", tile: int = 512, half: bool = True):
        if not HAS_ESRGAN:
            raise RuntimeError(f"realesrgan import failed: {ESRGAN_IMPORT_ERROR}")

        if device_str == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device_str)

        self.device = device
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        self.model = RealESRGANer(
            scale=4,
            model_path=str(weights_path),
            model=model,
            tile=tile,
            half=half and (self.device.type == "cuda"),
            device=self.device,
        )

        self.tile = tile
        self.half = half and (self.device.type == "cuda")

    def _predict_once(self, img: Image.Image, outscale: float = 4.0) -> Image.Image:
        # RealESRGANer expects a numpy array in BGR channel order.
        img_bgr = np.array(img)[:, :, ::-1]
        out_bgr, _ = self.model.enhance(img_bgr, outscale=outscale)
        return Image.fromarray(out_bgr[:, :, ::-1])

    def upscale_to_scale(self, img: Image.Image, target_scale: int) -> Image.Image:
        """
        Use one ESRGAN x4 pass, then finish with a high-quality resize if needed.
        This keeps Real-ESRGAN in the path without exploding memory for 6x/8x targets.
        """
        if target_scale <= 4:
            logging.debug(f"  ESRGAN pass to outscale={target_scale}")
            return self._predict_once(img, outscale=float(target_scale))

        logging.debug("  ESRGAN pass x4, then final resize")
        result = self._predict_once(img, outscale=4.0)
        final_scale = target_scale / 4.0
        new_w = int(img.width * target_scale)
        new_h = int(img.height * target_scale)
        if not math.isclose(final_scale, 1.0, rel_tol=1e-3):
            logging.debug(f"  Final resize to match exact scale: {new_w}x{new_h}")
            result = result.resize((new_w, new_h), Image.LANCZOS)

        return result

# ===== Fallback (OpenCV/PIL) =====
def upscale_fallback(img: Image.Image, scale: int) -> Image.Image:
    new_w = int(img.width * scale)
    new_h = int(img.height * scale)
    return img.resize((new_w, new_h), Image.BICUBIC)

# ===== Main =====
def main():
    ap = argparse.ArgumentParser(description="Batch upscale to A3@300DPI using Real-ESRGAN")
    ap.add_argument("--input", "-i", required=True, help="Input folder")
    ap.add_argument("--output", "-o", default="./output", help="Output folder")
    ap.add_argument("--weights", "-w", default="./weights/RealESRGAN_x4plus.pth", help="Path to ESRGAN weights")
    ap.add_argument("--device", "-d", default="auto", help="auto|cpu|cuda")
    ap.add_argument("--tile", type=int, default=512, help="Tile size for ESRGAN inference (0 disables tiling)")
    ap.add_argument("--format", "-f", default="png", choices=["png", "jpg"], help="Output format")
    ap.add_argument("--dpi", type=int, default=300, help="Set DPI metadata (e.g., 300)")
    ap.add_argument("--max-scale", type=int, default=MAX_SCALE, help="Max scale clamp (default 8)")
    ap.add_argument("--dry-run", action="store_true", help="Only print actions")
    ap.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    args = ap.parse_args()

    setup_logger(args.verbose)

    inp = Path(args.input)
    out = Path(args.output)
    ensure_dir(out)

    images = list_images(inp)
    if not images:
        logging.warning("No images found.")
        return

    # init ESRGAN if possible
    esrgan = None
    if HAS_ESRGAN and Path(args.weights).exists():
        try:
            esrgan = ESRGANWrapper(Path(args.weights), device_str=args.device, tile=args.tile)
            logging.info(f"Using Real-ESRGAN on device={esrgan.device}")
        except Exception as e:
            logging.warning(f"ESRGAN init failed, fallback used. Reason: {e}")
            esrgan = None
    else:
        reason = ESRGAN_IMPORT_ERROR if ESRGAN_IMPORT_ERROR is not None else "weights missing"
        logging.warning(f"ESRGAN not available -> fallback mode. Reason: {reason}")

    for p in images:
        img = pil_load(p)
        w, h = img.size

        # orientation-aware target
        if w >= h:
            target_w, target_h = A3_W, A3_H
        else:
            target_w, target_h = A3_H, A3_W

        scale = compute_scale(w, h, target_w, target_h, args.max_scale)

        logging.info(f"{p.name}: {w}x{h} -> target≥{target_w}x{target_h}, scale={scale}x")

        if args.dry_run:
            continue

        if esrgan is not None:
            up = esrgan.upscale_to_scale(img, scale)
        else:
            up = upscale_fallback(img, scale)

        # optional mild sharpen (PIL)
        # up = up.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=3))

        out_name = p.stem + f"_A3_{args.dpi}dpi.{args.format}"
        out_path = out / out_name

        pil_save(up, out_path, args.format, args.dpi)
        logging.info(f"  -> saved: {out_path} ({up.width}x{up.height})")

    logging.info("Done.")

if __name__ == "__main__":
    main()
