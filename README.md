# Real-ESRGAN A3 Upscaling Tool

This project provides a CLI tool to upscale images to **A3 @ 300 DPI** using Real-ESRGAN.

---

## 🔗 References

- Real-ESRGAN Repository:
  https://github.com/xinntao/Real-ESRGAN

- Weights (x4plus):
  https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth

---

## 🚀 Setup

### 1. Create Conda Environment
```bash
conda env create -f environment.yml
conda activate realesrgan-a3-upscale
```

### 2. Download Weights
```bash
mkdir -p weights
wget https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth -P weights
```

### 3. Run Setup Script (optional)
```bash
chmod +x setup.sh
./setup.sh
```

---

## 🧠 Usage

### Batch Upscaling
```bash
python upscale.py -i ./input -o ./output
```

### Verbose Mode
```bash
python upscale.py -i ./input -o ./output -v
```

---

## 📂 Input Structure

Place your images inside:
```
input/
  image1.jpg
  image2.png
```

---

## 📤 Output

Upscaled images will be written to:
```
output/
  image1_A3_300dpi.png
  image2_A3_300dpi.png
```

---

## ⚙️ How it Works

- Automatically detects image resolution
- Computes required upscale factor
- Uses Real-ESRGAN (x4plus) iteratively
- Ensures minimum A3 resolution (4961×3508 or 3508×4961)

---

## ⚠️ Notes

- If you see:
  `fallback mode`
  → Real-ESRGAN is not properly loaded (check weights path)

- Best results for:
  - Paintings
  - Abstract art
  - Low-resolution images

---

## 🔥 Tips

- Use PNG for best quality
- For very small images (<500px), expect 8× scaling
- GPU recommended (CUDA)

---

## 🧪 Test

```bash
python -c "from realesrgan import RealESRGAN; print('OK')"
```

---

## 🎯 Next Steps

- Add batch watcher
- Add tiling for large images
- Add automatic model selection
