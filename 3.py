import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


# BGR 转灰度（纯 numpy）
def rgb2gray(img):
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    return 0.114 * b + 0.587 * g + 0.299 * r


# 方法一：零填充（四周补 0，即黑色）
def my_pad_zero(img, pad):
    H, W = img.shape
    out = np.zeros((H + 2 * pad, W + 2 * pad), dtype=img.dtype)
    out[pad:pad + H, pad:pad + W] = img
    return out


# 方法二：边缘复制填充（用最外层像素值向外延拓）
def my_pad_replicate(img, pad):
    H, W = img.shape
    out = np.zeros((H + 2 * pad, W + 2 * pad), dtype=img.dtype)
    out[pad:pad + H, pad:pad + W] = img
    out[:pad, pad:pad + W] = img[0, :]                  # 上边
    out[pad + H:, pad:pad + W] = img[-1, :]             # 下边
    out[:, :pad] = out[:, pad:pad + 1]                  # 左边（含四角）
    out[:, pad + W:] = out[:, pad + W - 1:pad + W]      # 右边（含四角）
    return out


# 方法三：镜像填充（以边界为镜面反射，不含边界像素本身）
def my_pad_reflect(img, pad):
    assert pad <= img.shape[0] - 1 and pad <= img.shape[1] - 1
    tmp = np.concatenate([img[pad:0:-1], img, img[-2:-2 - pad:-1]], axis=0)          # 行方向镜像
    out = np.concatenate([tmp[:, pad:0:-1], tmp, tmp[:, -2:-2 - pad:-1]], axis=1)    # 列方向镜像
    return out


if __name__ == "__main__":
    os.makedirs("figures3", exist_ok=True)

    # 读取图片
    img = cv2.imread("btsox2ivzc3.jpg")
    gray = rgb2gray(img)

    # 取一小块区域（100x100），并加大填充宽度，方便肉眼观察边界效果
    crop = gray[200:300, 400:500]
    pad = 30

    methods = [
        ("zero padding", my_pad_zero),
        ("replicate padding", my_pad_replicate),
        ("reflect padding", my_pad_reflect),
    ]

    for name, func in methods:
        padded = func(crop, pad)
        print(f"{name:18s} padded shape: {padded.shape}, "
              f"corner value = {padded[0, 0]:.1f}")

    # 可视化：原图小块 + 三种填充结果
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    axes[0].imshow(crop, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"Original crop {crop.shape}")
    for ax, (name, func) in zip(axes[1:], methods):
        padded = func(crop, pad)
        ax.imshow(padded, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{name} (pad={pad})")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.savefig("figures3/padding_compare.png", dpi=150)
    plt.show()
