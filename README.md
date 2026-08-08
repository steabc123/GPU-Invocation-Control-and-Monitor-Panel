# GPU Invocation Control and Monitor Panel

简单的桌面面板，用于实时监控 GPU（RTX 3050）并模拟/展示 YOLO 训练进度。

主要功能
- GPU 实时指标：利用率、显存、温度、功耗、频率
- YOLO 训练模拟：epoch / loss / mAP / lr 的实时曲线
- 场景切换、启动/停止控制与参数调节

依赖与要求
- Python 3.8+
- matplotlib
- 可选：psutil（系统信息）、nvidia-ml-py3（pynvml，启用真实 GPU 支持）
- Windows 下请确保 Python 包含 tkinter

安装

pip install matplotlib psutil nvidia-ml-py3

运行

python main.py

注意
- 若未检测到 NVIDIA 驱动或 pynvml，会自动回退为模拟数据。

许可证
Apache-2.0 license
