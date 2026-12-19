import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from padding import zero_padding, replicate_padding


# 设置文件路径
base_dir = Path(__file__).resolve().parent
image_path = base_dir.parent / "images" / "original.jpg"

result_dir = base_dir / "results"
result_dir.mkdir(exist_ok=True)

# 读取 RGB 图片
image = np.array(Image.open(image_path).convert("RGB"))

# 设置填充宽度
pad = 50

# 手动实现两种填充
zero = zero_padding(image, pad)
replicate = replicate_padding(image, pad)

# 输出尺寸
print("Original:", image.shape)
print("Zero Padding:", zero.shape)
print("Replicate Padding:", replicate.shape)

# 可视化
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

images = [image, zero, replicate]

titles = [
    "Original Image",
    "Zero Padding",
    "Replicate Padding"
]

for ax, img, title in zip(axes, images, titles):
    ax.imshow(img)
    ax.set_title(title, fontsize=14)
    ax.axis("off")

plt.tight_layout()

plt.savefig(
    result_dir / "padding_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()