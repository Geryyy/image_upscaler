#!/usr/bin/env bash

set -e  # exit on error

ENV_NAME="realesrgan-a3-upscale"
ENV_FILE="environment.yml"
WEIGHTS_DIR="weights"
WEIGHTS_FILE="RealESRGAN_x4plus.pth"

echo "=============================="
echo " Real-ESRGAN Setup Script"
echo "=============================="

# # ===== 1. Check conda =====

# if ! command -v conda &> /dev/null
# then
# echo "❌ Conda not found. Install Miniconda/Anaconda first."
# exit 1
# fi

# # ===== 2. Create or update env =====

# if conda env list | grep -q "$ENV_NAME"; then
# echo "⚡ Environment exists → updating..."
# conda env update -f $ENV_FILE --prune
# else
# echo "🚀 Creating environment..."
# conda env create -f $ENV_FILE
# fi

# ===== 3. Activate env =====

echo "🔌 Activating environment..."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $ENV_NAME

# # ===== 4. Ensure pip packages ok =====

# echo "📦 Verifying pip packages..."
# pip install --upgrade pip

# ===== 5. Download weights =====

echo "📥 Checking weights..."
mkdir -p "$WEIGHTS_DIR"

WEIGHTS_PATH="$WEIGHTS_DIR/$WEIGHTS_FILE"
URL="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.3.0/RealESRGAN_x4plus.pth"

if [ ! -f "$WEIGHTS_PATH" ]; then
    echo "⬇️ Downloading RealESRGAN weights..."

    if command -v wget &> /dev/null; then
        wget "$URL" -O "$WEIGHTS_PATH"
    elif command -v curl &> /dev/null; then
        curl -L "$URL" -o "$WEIGHTS_PATH"
    else
        echo "❌ Neither wget nor curl found."
        exit 1
    fi

else
    echo "✅ Weights already exist"
fi

echo "🧪 Verifying Real-ESRGAN imports..."
python - <<'PY'
import sys
try:
    import torch
    try:
        import torchvision.transforms.functional_tensor  # noqa: F401
    except ModuleNotFoundError:
        import torchvision.transforms._functional_tensor as _functional_tensor
        sys.modules["torchvision.transforms.functional_tensor"] = _functional_tensor
    from basicsr.archs.rrdbnet_arch import RRDBNet  # noqa: F401
    from realesrgan.utils import RealESRGANer  # noqa: F401
    print("✅ Real-ESRGAN imports look good")
    print(f"   torch={torch.__version__}, cuda={torch.cuda.is_available()}")
except Exception as exc:
    print("⚠️ Real-ESRGAN import check failed:")
    print(f"   {exc}")
    print("   The CLI may fall back unless this environment is fixed.")
PY

echo "=============================="
echo "✅ Setup complete!"
echo "=============================="

echo ""
echo "👉 Next step:"
echo "conda activate $ENV_NAME"
echo "python upscale.py -i ./input -o ./output"
