import time

import numpy as np
import cv2
import matplotlib.pyplot as plt

from cv_utils import gaussian_kernel_2d, conv2d, conv2d_naive, to_float, to_uint8

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

img_bgr = cv2.imread("sample.png")
img = to_float(img_bgr)
H, W = img.shape[:2]

groups = [(3, 0.6), (7, 1.5), (15, 3.0), (25, 5.0)]

patch = img[100:140, 100:140]
K_test = gaussian_kernel_2d(7, 1.5)
ref_naive = conv2d_naive(patch, K_test)
fast = conv2d(patch, K_test)
print(f"\n[验证] for 循环 vs 向量化卷积，最大差 = {np.abs(ref_naive - fast).max():.2e}")

def mean_gradient(x):
    gray = x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    gx = np.abs(np.diff(gray, axis=1)).mean()
    gy = np.abs(np.diff(gray, axis=0)).mean()
    return (gx + gy) / 2

def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / mse)

results = []
print(f"\n{'ksize':>5} {'sigma':>6} {'耗时(s)':>8} {'PSNR(dB)':>9} {'平均梯度':>9}")
print("-" * 45)

for ksize, sigma in groups:
    K = gaussian_kernel_2d(ksize, sigma)
    t0 = time.perf_counter()
    out = conv2d(img, K, mode="replicate")
    dt = time.perf_counter() - t0

    results.append(dict(ksize=ksize, sigma=sigma, img=out, dt=dt,
                        psnr=psnr(img, out), grad=mean_gradient(out)))
    print(f"{ksize:>5} {sigma:>6} {dt:>8.2f} {psnr(img, out):>9.2f} "
          f"{mean_gradient(out):>9.5f}")

print(f"{'原图':>5} {'-':>6} {'-':>8} {'-':>9} {mean_gradient(img):>9.5f}")

def show(ax, data, title):
    ax.imshow(np.clip(data, 0, 1))
    ax.set_title(title, fontsize=10)
    ax.axis("off")

fig, axes = plt.subplots(1, 5, figsize=(20, 4))
show(axes[0], img, "原图")
for ax, r in zip(axes[1:], results):
    show(ax, r["img"], f"{r['ksize']}×{r['ksize']}, σ={r['sigma']}\n"
                       f"PSNR {r['psnr']:.1f} dB")
fig.suptitle("手写二维高斯卷积：不同核大小与 σ 的模糊效果", fontsize=13)
fig.tight_layout()
fig.savefig("q3_blur_full.png", dpi=110)

row = 260
xs = np.arange(60, 560)
gray = lambda x: x @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

fig3, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(xs, gray(img)[row, xs], color="k", lw=2.5, label="原图")
colors = ["tab:blue", "tab:green", "tab:orange", "tab:red"]
for c, r in zip(colors, results):
    ax.plot(xs, gray(r["img"])[row, xs], color=c, lw=1.4,
            label=f"{r['ksize']}×{r['ksize']}, σ={r['sigma']}")
ax.set_xlabel("列坐标 x")
ax.set_ylabel("灰度")
ax.set_title(f"第 {row} 行灰度剖面")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
fig3.tight_layout()
fig3.savefig("q3_profile.png", dpi=110)
