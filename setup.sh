#!/usr/bin/env bash
# =============================================================================
# Voice Assistant — Raspberry Pi Setup Script
# =============================================================================
# Tested on: Raspberry Pi OS (Bookworm/Bullseye), Python 3.11+
# Run once to install all system and Python dependencies.
# =============================================================================
set -euo pipefail

VENV_DIR="$(dirname "$0")/venv"

echo ""
echo "========================================"
echo "  Voice Assistant — RPi Setup"
echo "========================================"
echo ""

# ---------------------------------------------------------------------------
# 1. System packages
# ---------------------------------------------------------------------------
echo ">>> Installing system packages..."
sudo apt-get update -qq
sudo apt-get install -y \
    python3-pip \
    python3-venv \
    portaudio19-dev \
    libsndfile1 \
    espeak-ng \
    libespeak-ng-dev \
    ffmpeg

echo ">>> System packages installed."
echo ""

# ---------------------------------------------------------------------------
# 2. Python virtual environment
# ---------------------------------------------------------------------------
if [ ! -d "$VENV_DIR" ]; then
    echo ">>> Creating Python virtual environment at $VENV_DIR..."
    python3 -m venv "$VENV_DIR"
fi

echo ">>> Activating virtual environment..."
# shellcheck source=/dev/null
source "$VENV_DIR/bin/activate"

echo ">>> Upgrading pip..."
pip install --upgrade pip --quiet

echo ">>> Installing Python dependencies..."
pip install -r "$(dirname "$0")/requirements.txt"

echo ""
echo ">>> Python dependencies installed."
echo ""

# ---------------------------------------------------------------------------
# 3. Pre-download Whisper model so first run is fast
# ---------------------------------------------------------------------------
echo ">>> Pre-downloading Whisper 'base' model (this may take a minute)..."
python3 - <<'PYEOF'
from faster_whisper import WhisperModel
print("  Downloading 'base' model...")
WhisperModel("base", device="cpu", compute_type="int8")
print("  Model ready.")
PYEOF

echo ""

# ---------------------------------------------------------------------------
# 4. Verify espeak-ng works
# ---------------------------------------------------------------------------
echo ">>> Testing espeak-ng..."
if espeak-ng --version > /dev/null 2>&1; then
    echo "  espeak-ng OK: $(espeak-ng --version 2>&1 | head -1)"
else
    echo "  WARNING: espeak-ng not found. TTS will not work."
fi

echo ""
echo "========================================"
echo "  Setup complete!"
echo "========================================"
echo ""
echo "Next steps:"
echo ""
echo "  1. Set your Anthropic API key:"
echo "       export ANTHROPIC_API_KEY='sk-ant-...'"
echo "       # Or add it to ~/.bashrc / ~/.profile for persistence."
echo ""
echo "  2. Activate the virtual environment:"
echo "       source venv/bin/activate"
echo ""
echo "  3. (Optional) List audio devices to find your USB mic/speaker index:"
echo "       python main.py --list-devices"
echo ""
echo "  4. Run the assistant:"
echo "       python main.py"
echo "       python main.py --input 2 --output 3   # with specific device indices"
echo ""
echo "  Voice commands:"
echo "    'clear history'  — reset conversation context"
echo "    'goodbye'        — shut down the assistant"
echo ""
