import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image
from time import perf_counter

from task1.gaussian import gaussian_kernel
from task2.filtering import gaussian_filter


# 设置路径
base_dir = Path(__file__).resolve().parent

image_path = base_dir.parent / "images" / "original.jpg"

result_dir = base_dir / "results"
result_dir.mkdir(exist_ok=True)

# 读取原图
image = np.array(Image.open(image_path).convert("RGB"))

# 实验参数
params = [(5, 1), (15, 1), (15, 5), (31, 10)]

images = [image]
titles = ["Original"]

# 执行滤波实验
for size, sigma in params:

    print(f"Processing: {size}x{size}, sigma={sigma}")

    kernel = gaussian_kernel(size, sigma)

    start = perf_counter()

    filtered = gaussian_filter(image, kernel)

    elapsed = perf_counter() - start

    print(f"Time: {elapsed:.3f}s")

    images.append(filtered)
    titles.append(f"{size}x{size}, sigma={sigma}")

    # 保存单张滤波结果
    Image.fromarray(filtered).save(
        result_dir / f"blur_{size}x{size}_sigma{sigma}.png"
    )


# 创建画布
fig, axes = plt.subplots(2, 5, figsize=(20, 7))

h, w = image.shape[:2]

# 选取图片中心区域
cy, cx = h // 2, w // 2
r = max(1, min(h, w) // 10)

for i, (img, title) in enumerate(zip(images, titles)):

    # 第一行：完整图片
    axes[0, i].imshow(img)
    axes[0, i].set_title(title, fontsize=13)
    axes[0, i].axis("off")

    # 第二行：局部放大
    crop = img[cy-r:cy+r, cx-r:cx+r]

    axes[1, i].imshow(crop, interpolation="nearest")
    axes[1, i].axis("off")


fig.suptitle("Gaussian Filtering Comparison", fontsize=18)

plt.tight_layout()

plt.savefig(
    result_dir / "filter_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()