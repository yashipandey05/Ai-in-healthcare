#!/bin/bash
# ============================================================
#  Patient Privacy FL — One-Click Run Script (Linux/Mac)
# ============================================================
echo ""
echo "============================================================"
echo "  Patient Privacy-Preserving ML with Federated Learning"
echo "============================================================"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] Python3 is not installed."
    exit 1
fi

echo "[1/3] Installing dependencies..."
pip3 install -r requirements.txt --quiet

echo "[2/3] Running experiment..."
echo "       This may take 3-5 minutes. Please wait."
echo ""
python3 main.py

echo ""
echo "[3/3] Experiment complete!"
echo "  Results saved in the 'results' folder."
echo "============================================================"
