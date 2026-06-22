#!/bin/bash
# TakeMeter — One-click launcher
# Double-click this file in Finder, or run: bash run_takemeter.sh

set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

echo ""
echo "🏀 TakeMeter — NBA Discourse Classifier"
echo "========================================"

# Use Python 3 (tries python3 then python)
PY=$(command -v python3 || command -v python)
if [ -z "$PY" ]; then
  echo "❌ Python not found. Install from https://python.org and try again."
  exit 1
fi
echo "✅ Python: $($PY --version)"

# Install dependencies if missing
echo "Installing dependencies (gradio, transformers, torch, groq fallback)..."
$PY -m pip install gradio transformers torch groq --quiet --break-system-packages 2>/dev/null \
  || $PY -m pip install gradio transformers torch groq --quiet

echo "Dependencies ready."
echo ""
echo "Starting app..."
echo "   Default backend: fine-tuned DistilBERT from ./takemeter_model"
echo "   Optional public link: run with GRADIO_SHARE=true bash run_takemeter.sh"
echo ""
echo "   Press Ctrl+C to stop the server."
echo ""

$PY "$DIR/app.py"
