import numpy as np
import cv2
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

def gaussian_kernel_2d(ksize, sigma):
    r = (ksize - 1) / 2
    coords = np.arange(ksize) - r
    x, y = np.meshgrid(coords, coords)
    K = np.exp(-(x**2 + y**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
    return K / K.sum()


def opencv_kernel_2d(ksize, sigma):
    k1d = cv2.getGaussianKernel(ksize, sigma)
    return k1d @ k1d.T

groups = [(3, 0.6), (7, 1.5), (15, 3.0)]

print(f"{'ksize':>5} {'sigma':>6} {'核和':>8} {'中心权重':>10} "
      f"{'最大绝对误差':>14} {'相对误差':>10} {'allclose':>9}")
print("-" * 72)

results = []
for ksize, sigma in groups:
    K_manual = gaussian_kernel_2d(ksize, sigma)
    K_cv = opencv_kernel_2d(ksize, sigma)

    diff = np.abs(K_manual - K_cv)
    max_err = diff.max()
    rel_err = max_err / K_cv.max()
    center = K_manual[ksize // 2, ksize // 2]

    results.append(dict(ksize=ksize, sigma=sigma, manual=K_manual,
                        cv=K_cv, diff=diff, max_err=max_err))

    print(f"{ksize:>5} {sigma:>6} {K_manual.sum():>8.4f} {center:>10.4f} "
          f"{max_err:>14.2e} {rel_err:>10.2e} {str(np.allclose(K_manual, K_cv)):>9}")

K = gaussian_kernel_2d(9, 1.5)
k1d = cv2.getGaussianKernel(9, 1.5)
print(f"\n可分离性检查 (9x9, sigma=1.5): 二维核与一维外积的最大差 = "
      f"{np.abs(K - k1d @ k1d.T).max():.2e}")

n = len(results)
fig, axes = plt.subplots(n, 4, figsize=(16, 3.6 * n))
fig.suptitle("手动实现的二维高斯核 vs cv2.getGaussianKernel", fontsize=14)

for row, r in enumerate(results):
    ksize, sigma = r["ksize"], r["sigma"]
    ax0, ax1, ax2, ax3 = axes[row]

    im0 = ax0.imshow(r["manual"], cmap="viridis")
    ax0.set_title(f"手动核  {ksize}×{ksize}, σ={sigma}", fontsize=10)
    if ksize <= 9:
        for i in range(ksize):
            for j in range(ksize):
                ax0.text(j, i, f"{r['manual'][i, j]:.3f}", ha="center", va="center",
                         color="w", fontsize=7)
    plt.colorbar(im0, ax=ax0, fraction=0.046)

    im1 = ax1.imshow(r["cv"], cmap="viridis")
    ax1.set_title("OpenCV 核 (一维核外积)", fontsize=10)
    plt.colorbar(im1, ax=ax1, fraction=0.046)

    im2 = ax2.imshow(r["diff"], cmap="magma")
    ax2.set_title(f"|差值|  max = {r['max_err']:.1e}", fontsize=10)
    cb = plt.colorbar(im2, ax=ax2, fraction=0.046)
    cb.formatter.set_powerlimits((0, 0))

    c = ksize // 2
    idx = np.arange(ksize) - c
    ax3.plot(idx, r["manual"][c], "o-", lw=2, ms=5, label="手动")
    ax3.plot(idx, r["cv"][c], "--", lw=2, label="OpenCV")
    ax3.set_title(f"中心行剖面对比 (σ={sigma})", fontsize=10)
    ax3.set_xlabel("相对中心的位置")
    ax3.set_ylabel("权重")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8)

    for ax in (ax0, ax1, ax2):
        ax.set_xticks([])
        ax.set_yticks([])

fig.tight_layout()
fig.savefig("q2_kernels.png", dpi=120)

ksize, sigma = groups[-1]
K = gaussian_kernel_2d(ksize, sigma)
r = (ksize - 1) / 2
coords = np.arange(ksize) - r
X, Y = np.meshgrid(coords, coords)

fig2 = plt.figure(figsize=(7, 6))
ax = fig2.add_subplot(111, projection="3d")
ax.plot_surface(X, Y, K, cmap="viridis", edgecolor="none", alpha=0.95)
ax.set_title(f"二维高斯核曲面  {ksize}×{ksize}, σ={sigma}")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("权重", labelpad=12)
fig2.tight_layout()
fig2.savefig("q2_surface.png", dpi=120)
