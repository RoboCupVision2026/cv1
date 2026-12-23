#!/usr/bin/env bash
# Ubuntu 下安装 Python 和作业依赖，在仓库根目录执行：bash setup_ubuntu.sh

set -e

sudo apt-get update
sudo apt-get install -y python3 python3-pip python3-venv

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt

python check_env.py
