#!/bin/bash
# 3D LUT Viewer 启动脚本

cd "$(dirname "$0")"
source .venv/bin/activate
streamlit run app_lut_viewer.py --server.port 8501 --server.headless true

