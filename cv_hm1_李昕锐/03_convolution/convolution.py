#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
作业1 第3题：手写高斯模糊（滤波不调用 cv2）

运行：
    python convolution.py sample jpg     # 指定图片意面
"""

import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "output"))
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({"savefig.dpi": 150, "axes.titleweight": "bold", "font.size": 9})


# ---------------------------------------------------------------- 手写滤波
def gaussian_kernel(ksize, sigma):
    """二维高斯核，归一化到和为 1"""
    ax = np.arange(ksize) - (ksize - 1) / 2
    xx, yy = np.meshgrid(ax, ax)
    k = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def convolve(channel, kernel):
    """单通道卷积（不调用 cv2）

    本质是 out[m,n] = Σ w[i,j]·f[m+i,n+j]
    """
    ph, pw = kernel.shape[0] // 2, kernel.shape[1] // 2
    padded = np.pad(channel, ((ph, ph), (pw, pw)), mode="reflect")
    h, w = channel.shape
    out = np.zeros((h, w))
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            if kernel[i, j]:
                out += kernel[i, j] * padded[i:i + h, j:j + w]
    return out


def gaussian_blur(img, ksize, sigma):
    """逐通道卷积后合并"""
    k = gaussian_kernel(ksize, sigma)
    chans = [convolve(img[:, :, c].astype(np.float64), k) for c in range(img.shape[2])]
    return np.clip(np.rint(np.stack(chans, axis=2)), 0, 255).astype(np.uint8)


def sharpness(img):
    """锐度 = 拉普拉斯响应方差，越大越清晰"""
    gray = img @ np.array([0.114, 0.587, 0.299])  
    lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
    return convolve(gray.astype(np.float64), lap).var()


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


def crop_box(img, w=200, h=150):
    """取中间偏下一块（细节最丰富）"""
    H, W = img.shape[:2]
    return max(0, min(int(W * 0.32), W - w)), max(0, min(int(H * 0.33), H - h)), w, h


def fig_sigma(img, ksize=15, sigmas=(0.5, 1.0, 2.0, 4.0)):
    fig, axes = plt.subplots(1, len(sigmas) + 1, figsize=(3 * (len(sigmas) + 1), 2.8))
    show(axes[0], img, f"original {img.shape[1]}x{img.shape[0]}")
    for ax, s in zip(axes[1:], sigmas):
        show(ax, gaussian_blur(img, ksize, s), f"k={ksize}, sigma={s}")
    fig.suptitle(f"Effect of sigma (k fixed at {ksize}) — hand-written convolution",
                 fontweight="bold")
    return save(fig, "03_sigma_sweep.png")


def fig_size(img, sigma=2.0, sizes=(3, 7, 15, 31)):
    x0, y0, w, h = crop_box(img)
    patch = img[y0:y0 + h, x0:x0 + w]
    fig, axes = plt.subplots(1, len(sizes) + 1, figsize=(3 * (len(sizes) + 1), 3.0))
    show(axes[0], patch, f"original (crop {w}x{h})\nsharpness={sharpness(patch):.0f}")
    for ax, k in zip(axes[1:], sizes):
        out = gaussian_blur(patch, k, sigma)
        cover = min(k, 6 * sigma + 1) / (6 * sigma + 1) * 100
        show(ax, out, f"k={k}, sigma={sigma}\ncoverage={cover:.0f}%  sharpness={sharpness(out):.0f}")
    fig.suptitle(f"Effect of kernel size (sigma fixed at {sigma}) — small kernel truncates the tail",
                 fontweight="bold")
    return save(fig, "03_size_sweep.png")


def fig_zoom(img, sigmas=(0.5, 1.0, 2.0)):
    x0, y0, w, h = crop_box(img)
    patch = img[y0:y0 + h, x0:x0 + w]
    fig, axes = plt.subplots(1, len(sigmas) + 1, figsize=(3 * (len(sigmas) + 1), 3.0))
    show(axes[0], patch, f"original (crop {w}x{h})\nsharpness={sharpness(patch):.0f}")
    for ax, s in zip(axes[1:], sigmas):
        out = gaussian_blur(patch, 15, s)
        show(ax, out, f"k=15, sigma={s}\nsharpness={sharpness(out):.0f}")
    fig.suptitle(f"Zoomed detail ({w}x{h}) — blur destroys high-frequency texture", fontweight="bold")
    return save(fig, "03_detail_zoom.png")


def find_image():
    for ext in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        p = os.path.join(HERE, "images", "sample" + ext)
        if os.path.exists(p):
            return p
    return None

#main
def main():
    path = sys.argv[1] if len(sys.argv) > 1 else find_image()
    if not path or not os.path.exists(path):
        print("用法: python convolution.py 图片路径")
        return 1

    img = cv2.imread(path)
    if img is None:  
        from PIL import Image
        img = np.array(Image.open(path).convert("RGB"))[:, :, ::-1]

    print(f"图片: {path}  ({img.shape[1]}x{img.shape[0]})")

    # 自检
    k = gaussian_kernel(9, 2.0)
    flat = np.full((40, 40), 123.0)
    print(f"自检 常数图不变性 : {np.abs(convolve(flat, k) - 123).max():.2e}")
    imp = np.zeros((41, 41))
    imp[20, 20] = 1.0
    resp = convolve(imp, k)[16:25, 16:25]
    print(f"自检 脉冲响应=核  : {np.abs(resp - k).max():.2e}")

    fig_sigma(img)
    fig_size(img)
    fig_zoom(img)

    out = os.path.join(OUT_DIR, "03_blurred_k15_s2.png")
    cv2.imwrite(out, gaussian_blur(img, 15, 2.0))
    print(f"[图] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
