#!/usr/bin/env bash
# TideCrew Stage 1 setup for Raspberry Pi 5 (64-bit Raspberry Pi OS). Run from inside the tidecrew folder:
#   bash setup_pi.sh
set -e
echo "==> 1/5 Updating the operating system (a few minutes)"
sudo apt update && sudo apt full-upgrade -y
echo "==> 2/5 Installing Python tools"
sudo apt install -y python3-venv python3-pip git curl
echo "==> 3/5 Creating the virtual environment (.venv) and installing packages"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
echo "==> 4/5 Installing Ollama (the local LLM runtime)"
if ! command -v ollama >/dev/null; then curl -fsSL https://ollama.com/install.sh | sh; fi
echo "==> 5/5 Downloading the model (about 2 GB)"
ollama pull llama3.2:3b
echo "Done. Start the dashboard with:  .venv/bin/streamlit run app.py"
