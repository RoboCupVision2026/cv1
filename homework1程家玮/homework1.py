import argparse
import math
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 默认使用的三组参数。每组按“核尺寸、标准差”填写。
DEFAULT_KERNELS = [(5, 0.8), (5, 1.6), (11, 1.6)]


def gaussian_kernel(size, sigma):
    if size < 1 or size % 2 == 0:
        raise ValueError("高斯核尺寸必须是正奇数")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma 必须是有限的正数")

    center = size // 2
    kernel = np.zeros((size, size))

    # 让中心的坐标为 (0, 0)，逐个计算格子里的权重。
    for row in range(size):
        for col in range(size):
            x = (col - center) / sigma
            y = (row - center) / sigma
            kernel[row, col] = math.exp(-0.5 * (x * x + y * y))

    # 每个权重都除以总和，使整个核的权重和为 1。
    return kernel / kernel.sum()


def opencv_kernel(size, sigma):
    # OpenCV 先生成一列权重，再做外积得到二维核。
    column = cv2.getGaussianKernel(size, sigma, cv2.CV_64F)
    weights = column.flatten()
    return np.outer(weights, weights)


def pad_image(image, radius, mode):
    height, width = image.shape
    new_height = height + 2 * radius
    new_width = width + 2 * radius
    padded = np.zeros((new_height, new_width), dtype=image.dtype)

    if mode == "zero":
        # 把原图放到全零数组的中间。
        padded[radius:radius + height, radius:radius + width] = image
    elif mode == "edge":
        for row in range(new_height):
            for col in range(new_width):
                # 减去填充宽度，得到对应的原图坐标。
                # 坐标越界时，取最近一行或一列。
                old_row = min(max(row - radius, 0), height - 1)
                old_col = min(max(col - radius, 0), width - 1)
                padded[row, col] = image[old_row, old_col]
    else:
        raise ValueError(f"未知的填充方式：{mode}")

    return padded


def manual_filter(image, kernel, mode):
    height, width = image.shape
    size = kernel.shape[0]
    padded = pad_image(image, size // 2, mode)
    result = np.zeros((height, width))

    for row in range(height):
        for col in range(width):
            # 取出当前窗口，对应位置相乘，再把乘积加起来。
            window = padded[row:row + size, col:col + size]
            products = window * kernel
            result[row, col] = products.sum()

    return result


def save_kernel_comparison(comparisons, destination):
    rows = len(comparisons)
    fig, axes = plt.subplots(rows, 2, figsize=(7, 2.8 * rows),
                             squeeze=False, layout="constrained")

    # 所有热力图用同一个最大值，这样同一种颜色代表同一个权重。
    highest = 0
    for label, manual, reference in comparisons:
        highest = max(highest, manual.max(), reference.max())

    for row in range(rows):
        label, manual, reference = comparisons[row]
        left = axes[row, 0]
        right = axes[row, 1]
        heatmap = left.imshow(manual, cmap="viridis", vmin=0, vmax=highest,
                              interpolation="nearest")
        right.imshow(reference, cmap="viridis", vmin=0, vmax=highest,
                     interpolation="nearest")
        left.set_title(f"Manual | {label}")
        right.set_title(f"OpenCV | {label}")
        left.set_xticks([])
        left.set_yticks([])
        right.set_xticks([])
        right.set_yticks([])

    fig.colorbar(heatmap, ax=axes.ravel().tolist(), label="Kernel weight", shrink=0.7)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def save_images(panels, destination):
    rows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(8, 3.1 * rows),
                             layout="constrained")
    for ax in axes.flat:
        ax.axis("off")

    for ax, (title, image) in zip(axes.flat, panels):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title)

    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="二维高斯滤波实验")
    parser.add_argument("--image", type=Path, default=folder / "input.png")
    parser.add_argument("--output-dir", type=Path, default=folder / "results")
    parser.add_argument("--kernel", action="append", nargs=2, metavar=("SIZE", "SIGMA"),
                        help="指定核尺寸和标准差，可重复使用这个参数")
    args = parser.parse_args()

    # 没有传入参数时，就用文件开头的三组默认参数。
    params = args.kernel or DEFAULT_KERNELS
    comparisons = []
    print(f"OpenCV {cv2.__version__}")

    # 第 2 项：计算两种核，打印权重和及最大绝对误差。
    for size, sigma in params:
        try:
            size = int(size)
            sigma = float(sigma)
            manual = gaussian_kernel(size, sigma)
        except ValueError as error:
            parser.error(str(error))

        reference = opencv_kernel(size, sigma)
        difference = np.abs(manual - reference)
        label = f"{size} x {size}, sigma={sigma:g}"
        print(f"{label} | sum={manual.sum():.12f} | max abs error={difference.max():.3e}")
        comparisons.append((label, manual, reference))

    with Image.open(args.image) as source:
        gray = source.convert("L")
        gray.thumbnail((384, 384))
        image = np.array(gray, dtype=float)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_kernel_comparison(comparisons, args.output_dir / "kernels.png")

    # 第 3 项：在同一张图上比较不同的核，统一使用边缘复制。
    blur_panels = [("Original", image)]
    for label, manual, _ in comparisons:
        blurred = manual_filter(image, manual, "edge")
        blur_panels.append((label, blurred))
    save_images(blur_panels, args.output_dir / "blur.png")

    # 第 4 项：两种填充用同一个核，方便比较边缘的变化。
    border_kernel = gaussian_kernel(21, 4.0)
    radius = border_kernel.shape[0] // 2
    zero_padded = pad_image(image, radius, "zero")
    edge_padded = pad_image(image, radius, "edge")
    zero_blur = manual_filter(image, border_kernel, "zero")
    edge_blur = manual_filter(image, border_kernel, "edge")

    padding_panels = [
        ("Zero padding", zero_padded),
        ("Edge replication", edge_padded),
        ("Blur with zero padding", zero_blur),
        ("Blur with edge replication", edge_blur),
    ]
    save_images(padding_panels, args.output_dir / "padding.png")
    print(f"Figures saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
