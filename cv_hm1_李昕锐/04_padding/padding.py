#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
作业1 第4题：手写边界 padding

实现两种：
    copy edge   复制最近的边缘像素（Replicate）—— 边缘被"拉伸"成条纹
    wrap        环绕平铺（Wrap around）—— 对边的像素被搬到这一边，接缝明显

"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "output"))
IMG_DIR = os.path.join(HERE, "images")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({"savefig.dpi": 150, "axes.titleweight": "bold", "font.size": 9})

MODES = ["copy edge", "wrap"]


#
def index_axis(n, p, mode):
    """算出 [-p, n+p) 每个位置该取源图的哪个下标（不调 np.pad / cv2.copyMakeBorder）"""
    idx = np.arange(-p, n + p)
    if mode == "copy edge":
        return np.clip(idx, 0, n - 1)   
    if mode == "wrap":
        return idx % n                 
    raise ValueError(mode)


def pad_image(img, p, mode):
    """各扩 p 像素，返回 (h+2p, w+2p)"""
    ri = index_axis(img.shape[0], p, mode)
    ci = index_axis(img.shape[1], p, mode)
    return img[np.ix_(ri, ci)]


def convolve_with_padding(img, kernel, mode):
    """先 pad，再只在原图区域做卷积 —— 这样输出的边界才体现 padding 的影响"""
    p = kernel.shape[0] // 2
    padded = pad_image(img.astype(np.float64), p, mode)
    h, w = img.shape[:2]
    out = np.zeros((h, w, img.shape[2]), dtype=np.float64)
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            if kernel[i, j]:
                out += kernel[i, j] * padded[i:i + h, j:j + w]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def gaussian_kernel(ksize, sigma):
    ax = np.arange(ksize) - (ksize - 1) / 2
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return k / k.sum()


#图片
def show(ax, bgr, title):
    ax.imshow(bgr[:, :, ::-1])
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[图] {path}")
    return path


def brightest_corner(gray, cw, ch):
    """四个角里挑最亮的一块 """
    H, W = gray.shape
    cands = [(0, 0), (W - cw, 0), (0, H - ch), (W - cw, H - ch)]
    means = [gray[y:y + ch, x:x + cw].mean() for x, y in cands]
    x, y = cands[int(np.argmax(means))]
    return int(x), int(y)


def fig_modes(img, p=30, cw=190, ch=130):
    """直接把 padding 后的画布画出来，红框 = 原图区域"""
    H, W = img.shape[:2]
    patch = img[int(H * 0.30):int(H * 0.30) + ch, int(W * 0.28):int(W * 0.28) + cw]

    fig, axes = plt.subplots(1, len(MODES) + 1, figsize=(3.4 * (len(MODES) + 1), 3.2))
    show(axes[0], patch, f"original {patch.shape[1]}x{patch.shape[0]}")
    for ax, mode in zip(axes[1:], MODES):
        canvas = pad_image(patch, p, mode)
        show(ax, canvas, f"{mode}\n+{p}px on each side")
        ax.add_patch(Rectangle((p - 0.5, p - 0.5), patch.shape[1], patch.shape[0],
                               fill=False, edgecolor="red", lw=1.5))
    fig.suptitle(f"Hand-written padding (+{p}px each side) — red box = original region",
                 fontweight="bold")
    return save(fig, "04_padding_modes.png")


def fig_blur(img, ksize=31, sigma=6.0):
    """同一种模糊、不同 padding：边界带会出现什么差别"""
    k = gaussian_kernel(ksize, sigma)
    gray = img @ np.array([0.114, 0.587, 0.299])

    cw, ch = 230, 170
    x0, y0 = brightest_corner(gray, cw, ch)
    print(f"放大区域: 最亮角落 ({x0},{y0})  {cw}x{ch}")

    fig, axes = plt.subplots(2, len(MODES) + 1, figsize=(3.8 * (len(MODES) + 1), 6.4))
    show(axes[0, 0], img, "original")
    show(axes[1, 0], img[y0:y0 + ch, x0:x0 + cw], "original (corner)")

    outs = {}
    for col, mode in enumerate(MODES, start=1):
        out = convolve_with_padding(img, k, mode)
        outs[mode] = out
        show(axes[0, col], out, mode)
        show(axes[1, col], out[y0:y0 + ch, x0:x0 + cw], f"{mode} (corner zoom)")

    fig.suptitle(f"Same Gaussian blur (k={ksize}, sigma={sigma}), different padding",
                 fontweight="bold")
    save(fig, "04_padding_blur.png")
    return outs, (x0, y0, cw, ch), ksize


def fig_diff(outs, ksize, gain=6):
    """两种 padding 的差异图 —— 只在边界带宽内亮，内部全黑"""
    d = np.abs(outs["copy edge"].astype(np.float64) - outs["wrap"].astype(np.float64)).max(axis=2)
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    im = ax.imshow(d * gain, cmap="inferno")
    ax.set_title(f"|copy edge - wrap| x{gain}  (max = {d.max():.0f})\n"
                 f"bright frame = border band, width = k//2 = {ksize // 2}px",
                 fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    ax.set_xlabel("the two paddings only differ inside the border band; interior is identical")
    return save(fig, "04_padding_diff.png")


# main
def find_image():
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        p = os.path.join(IMG_DIR, "sample" + ext)
        if os.path.exists(p):
            return p
    return None


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else find_image()
    if not path or not os.path.exists(path):
        print("用法: python padding.py 图片路径")
        return 1

    img = cv2.imread(path)
    if img is None:  
        from PIL import Image
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]

    print(f"图片: {path}  ({img.shape[1]}x{img.shape[0]})")
    print(f"实现的 padding: {', '.join(MODES)}\n")
    patch = img[:60, :80]
    for mode in MODES:
        canvas = pad_image(patch, 10, mode)
        same = np.array_equal(canvas[10:70, 10:90], patch)
        print(f"自检 {mode:<10} 中间区域未被改动: {same}")
    print()

    fig_modes(img)
    outs, box, ksize = fig_blur(img)
    a, b = outs["copy edge"].astype(np.float64), outs["wrap"].astype(np.float64)
    diff = np.abs(a - b)
    band = np.zeros(diff.shape[:2], bool)
    band[:ksize, :] = band[-ksize:, :] = True
    band[:, :ksize] = band[:, -ksize:] = True

    fig_diff(outs, ksize)

    print()
    print(f"{'比较对象':<28}{'平均差':>10}{'最大差':>10}")
    print("-" * 48)
    print(f"{'内部区域（不含边界带）':<24}{diff[~band].mean():>10.2f}{diff[~band].max():>10.0f}")
    print(f"{'边界带（宽 ' + str(ksize) + 'px）':<24}{diff[band].mean():>10.2f}{diff[band].max():>10.0f}")
    print()
    print("解读：两种 padding 只影响宽 k//2 的边界带，图像内部完全相同。")
    print("      copy edge 把边缘拉成条纹；wrap 把对边内容搬过来，跨边缘的结构会错位。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
