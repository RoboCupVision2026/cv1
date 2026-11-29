#main函数
import cv2
import matplotlib

import matplotlib.pyplot as plt
from pathlib import Path

from gaussian_k import gaussian_kernel
from gaussian_f import gaussian_filter

plt.rcParams["axes.unicode_minus"] = False


#获取当前Python文件的目录
base_dir = Path(__file__).resolve().parent

#读取原始图片
image = cv2.imread(str(base_dir / "images" / "test.jpg"))

if image is None:
    raise ValueError("图片读取失败，请检查路径")

#BGR 转换为 RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

#三次测试
params = [
    (3, 0.5),
    (13, 2.0),
    (43, 7.0)
]

fig = plt.figure(figsize=(12, 10))

ax = fig.add_subplot(2, 2, 1)
ax.imshow(image)
ax.set_title("orevious graph")
ax.axis("off")

#高斯滤波
for index, (size, sigma) in enumerate(params):

    print(f"size={size}, sigma={sigma}")

    kernel = gaussian_kernel(size, sigma)

    result = gaussian_filter(image, kernel, mode="edge")

    ax = fig.add_subplot(2, 2, index + 2)

    ax.imshow(result)
    ax.set_title(f"gaussian fliter size={size}, sigma={sigma}")
    ax.axis("off")


plt.tight_layout()

results_dir = base_dir / "results"
results_dir.mkdir(exist_ok=True)

plt.savefig(
    results_dir / "gaussian_filter_comparison.png",
    dpi=300
)