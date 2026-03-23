# Real-ESRGAN A3 Upscaling Tool

This project provides a CLI tool to upscale images to A3 at 300 DPI using Real-ESRGAN.

## References

- Real-ESRGAN repository:
  https://github.com/xinntao/Real-ESRGAN
- RealESRGAN_x4plus weights:
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.3.0/RealESRGAN_x4plus.pth

## Setup

### 1. Create the Conda environment

```bash
conda env create -f environment.yml
conda activate realesrgan-a3-upscale
```

### 2. Download weights

```bash
mkdir -p weights
wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.3.0/RealESRGAN_x4plus.pth -P weights
```

### 3. Optional setup helper

```bash
chmod +x setup.sh
./setup.sh
```

## Important

- Run the script from the `realesrgan-a3-upscale` Conda environment.
- Use `python`, not system `python3`, after activating the environment.
- The script now uses the correct `RealESRGANer` API internally.
- For `6x` and `8x` targets, it performs one Real-ESRGAN pass and then a high-quality resize to avoid CUDA out-of-memory errors.
- Tiled inference is enabled by default with `--tile 512`.

## Usage

### Batch upscaling

```bash
conda activate realesrgan-a3-upscale
python upscale.py -i ./input -o ./output
```

### Verbose mode

```bash
conda activate realesrgan-a3-upscale
python upscale.py -i ./input -o ./output -v
```

### With a smaller tile size for tighter GPU memory

```bash
conda activate realesrgan-a3-upscale
python upscale.py -i ./input -o ./output --tile 256 -v
```

## Input structure

Place your images inside:

```text
input/
  image1.jpg
  image2.png
```

## Output

Upscaled images are written to:

```text
output/
  image1_A3_300dpi.png
  image2_A3_300dpi.png
```

## How It Works

- Detects image resolution automatically.
- Computes the required upscale factor for A3 at 300 DPI.
- Uses the RealESRGAN_x4plus model for the main enhancement step.
- Applies a final high-quality resize when the target scale is above `4x`.
- Preserves orientation by targeting either `4961x3508` or `3508x4961`.

## Troubleshooting

- If you see `fallback mode`, Real-ESRGAN could not be initialized. Run with `-v` to see the exact reason.
- If you hit GPU memory issues, lower the tile size with `--tile 256` or `--tile 128`.
- If the command works with `python` inside Conda but not with `python3`, you are likely using the wrong interpreter.

## Quick Check

```bash
conda activate realesrgan-a3-upscale
python upscale.py -i ./input -o ./output --dry-run -v
```
