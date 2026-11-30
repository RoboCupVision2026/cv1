import numpy as np
import cv2
import matplotlib.pyplot as plt

from cv_utils import gaussian_kernel_2d, pad_image, conv2d, to_float, to_uint8

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

MODES = [
    ("zero", "补 0 (zero)"),
    ("replicate", "复制边缘 (replicate)"),
    ("reflect", "镜像·含边缘 (reflect)"),
    ("reflect101", "镜像·不含边缘 (reflect101)"),
]

img_bgr = cv2.imread("sample.png")
img = to_float(img_bgr)
H, W = img.shape[:2]

pad = 35
y1, x1, size = 140, 360, 90
crop = img[y1:y1 + size, x1:x1 + size]

fig, axes = plt.subplots(1, 5, figsize=(19, 4.4))
axes[0].imshow(np.clip(crop, 0, 1), interpolation="nearest")
axes[0].set_title("原图局部 90×90", fontsize=10)
axes[0].axis("off")

for ax, (mode, name) in zip(axes[1:], MODES):
    p = pad_image(crop, pad, mode)
    ax.imshow(np.clip(p, 0, 1), interpolation="nearest")
    ax.add_patch(plt.Rectangle((pad - 0.5, pad - 0.5), size, size,
                               fill=False, ec="yellow", lw=1.3, ls="--"))
    ax.set_title(f"{name}\npad={pad}", fontsize=10)
    ax.axis("off")

fig.suptitle("四种边界填充", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.88])
fig.savefig("q4_padding.png", dpi=120)

ksize, sigma = 25, 5.0
r = ksize // 2
K = gaussian_kernel_2d(ksize, sigma)

outs = {mode: conv2d(img, K, mode=mode) for mode, _ in MODES}
print(f"\n卷积核 {ksize}×{ksize}, σ={sigma}，边界带宽度 r={r} 像素")
print(f"{'padding':<12}{'边界带平均亮度':>14}{'全图与原图差异':>16}{'边界带差异':>12}")
print("-" * 56)

for mode, _ in MODES:
    out = outs[mode]

    border = np.zeros((H, W), bool)
    border[:r, :] = border[-r:, :] = True
    border[:, :r] = border[:, -r:] = True

    print(f"{mode:<12}{out[border].mean():>14.4f}"
          f"{np.abs(out - img).mean():>16.4f}"
          f"{np.abs(out - outs['replicate'])[border].mean():>12.4f}")

cy, cx, cs = 0, 0, 150
fig2, axes2 = plt.subplots(1, 4, figsize=(20, 5))
for ax, mode in zip(axes2[:3], ["zero", "replicate", "reflect101"]):
    ax.imshow(np.clip(outs[mode][cy:cy + cs, cx:cx + cs], 0, 1), interpolation="nearest")
    ax.set_title(f"{mode} 的滤波结果（左上角 {cs}×{cs}）", fontsize=10)
    ax.axis("off")

ax = axes2[3]
xs = np.arange(0, 120)
for mode in ["zero", "replicate", "reflect101"]:
    ax.plot(xs, outs[mode][10, xs].mean(axis=1), lw=1.5, label=mode)
ax.plot(xs, img[10, xs].mean(axis=1), "k--", lw=1, label="原图")
ax.set_title("第 10 行靠近左边界处的亮度", fontsize=10)
ax.set_xlabel("列坐标 x")
ax.set_ylabel("灰度")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)

fig2.suptitle("补 0 会在边界拉出暗边，复制/镜像则能保持边缘亮度", fontsize=13)
fig2.tight_layout()
fig2.savefig("q4_border_effect.png", dpi=120)

print("\n已生成 q4_padding.png / q4_border_effect.png")
