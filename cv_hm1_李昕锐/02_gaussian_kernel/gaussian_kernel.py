#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
作业1.2


本代码；
1. 用二维高斯函数 G(x,y) = 1/(2πσ²)·exp(-(x²+y²)/(2σ²)) 手写核并归一化
2. 用 cv2.getGaussianKernel 生成答案，并且逐元素对比
3. 理论上会输出 3 张图 + 1 张数值对比表

"""

from __future__ import annotations

import os

import numpy as np

import matplotlib

matplotlib.use("Agg")  
import matplotlib.pyplot as plt

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "output"))
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 100,
        "savefig.dpi": 150,
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.titleweight": "bold",
        "figure.facecolor": "white",
    }
)


COMBOS = [(3, 0.5), (5, 1.0), (7, 1.5), (15, 3.0)]


def gaussian_kernel_2d(ksize: int, sigma: float | None = None) -> np.ndarray:
    """
    手写二维高斯滤波核（已归一化，元素和为 1）。
    """
    if ksize % 2 == 0:
        raise ValueError("ksize 必须是奇数，否则核没有唯一的中心像素")

    if sigma is None or sigma <= 0:
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8

    axis = np.arange(ksize, dtype=np.float64) - (ksize - 1) / 2.0
    xx, yy = np.meshgrid(axis, axis, indexing="ij")

    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()  


def opencv_kernel_2d(ksize: int, sigma: float) -> np.ndarray:
    """
    用 OpenCV 生成同样大小的二维高斯核。
    """
    k1 = cv2.getGaussianKernel(ksize, sigma).ravel()
    return np.outer(k1, k1)


def compare(ksize: int, sigma: float) -> dict:
    """计算手工核与 OpenCV 核的差异指标"""
    mine = gaussian_kernel_2d(ksize, sigma)
    ref = opencv_kernel_2d(ksize, sigma)
    diff = np.abs(mine - ref)
    return {
        "ksize": ksize,
        "sigma": sigma,
        "mine": mine,
        "ref": ref,
        "diff": diff,
        "sum_mine": float(mine.sum()),
        "sum_ref": float(ref.sum()),
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "max_rel": float((diff / np.maximum(ref, 1e-300)).max()),
        "symmetry": float(np.abs(mine - mine.T).max()),
        "center": float(mine[ksize // 2, ksize // 2]),
    }


# ---------------------------------------------------------------- 绘图工具
def _annotate(ax, mat: np.ndarray, fmt: str = "{:.3f}", limit: int = 5) -> None:
    """在热力图上写数值（核太大就不写了，否则会糊成一片）。"""
    if mat.shape[0] > limit:
        return
    n = mat.shape[0]
    for i in range(n):
        for j in range(n):
            val = mat[i, j]
            ax.text(
                j, i, fmt.format(val),
                ha="center", va="center",
                fontsize=7.2,
                color="black" if val < 0.75 * mat.max() else "white",
            )


def _heat(ax, mat, title, cmap="viridis", vmax=None, annotate=True):
    im = ax.imshow(mat, cmap=cmap, vmax=vmax if vmax else mat.max())
    ax.set_title(title)
    n = mat.shape[0]
    step = max(1, n // 8)
    ax.set_xticks(range(0, n, step))
    ax.set_yticks(range(0, n, step))
    ax.tick_params(labelsize=6.5, length=0)
    if n <= 15:
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.6, alpha=0.5)
        ax.tick_params(which="minor", length=0)
    if annotate:
        _annotate(ax, mat)
    return im


# 图 1
def fig_compare(results: list[dict]) -> str:
    """手工核 / OpenCV 核 / 误差 / 3D 形状，一行一组。"""
    n = len(results)
    fig = plt.figure(figsize=(13.2, 3.1 * n + 0.4))
    gs = fig.add_gridspec(
        n, 4, width_ratios=[1, 1, 1, 1.2],
        hspace=0.42, wspace=0.28, top=0.945, bottom=0.02, left=0.04, right=0.99,
    )

    for row, res in enumerate(results):
        k, s = res["ksize"], res["sigma"]
        vmax = max(res["mine"].max(), res["ref"].max())

        ax1 = fig.add_subplot(gs[row, 0])
        _heat(ax1, res["mine"], f"manual  k={k}, sigma={s}", vmax=vmax)

        ax2 = fig.add_subplot(gs[row, 1])
        _heat(ax2, res["ref"], f"cv2.getGaussianKernel  k={k}, sigma={s}", vmax=vmax)

        ax3 = fig.add_subplot(gs[row, 2])
        dmax = max(res["diff"].max(), 1e-18)
        _heat(ax3, res["diff"], f"|difference|  max={dmax:.2e}",
              cmap="magma", vmax=dmax, annotate=False)
        if k <= 5:
            for i in range(k):
                for j in range(k):
                    ax3.text(j, i, f"{res['diff'][i, j]:.0e}", ha="center", va="center",
                             fontsize=6.5, color="white")

        ax4 = fig.add_subplot(gs[row, 3], projection="3d")
        axx = np.arange(k) - (k - 1) / 2.0
        X, Y = np.meshgrid(axx, axx, indexing="ij")
        ax4.plot_surface(X, Y, res["mine"], cmap="viridis", linewidth=0, antialiased=True)
        ax4.set_title(f"3D surface  centre={res['center']:.4f}")
        ax4.set_xlabel("x", fontsize=7)
        ax4.set_ylabel("y", fontsize=7)
        for axis in (ax4.xaxis, ax4.yaxis, ax4.zaxis):
            axis.set_major_locator(plt.MaxNLocator(4))
        ax4.tick_params(labelsize=6)

    fig.suptitle(
        "Task 2 — hand-written 2D Gaussian kernel vs OpenCV (element-wise)",
        fontsize=12, fontweight="bold", y=0.995,
    )
    path = os.path.join(OUT_DIR, "02_kernel_compare.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# 图 2
def fig_sigma_effect(ksize: int = 11) -> str:
    """固定核大小，扫描 sigma：看重尾粗细与边缘权重。"""
    sigmas = [0.5, 1.0, 2.0, 4.0]
    fig, axes = plt.subplots(2, len(sigmas), figsize=(3.2 * len(sigmas), 6.2))
    fig.subplots_adjust(hspace=0.45, wspace=0.3)

    for col, sigma in enumerate(sigmas):
        mine = gaussian_kernel_2d(ksize, sigma)
        ref = opencv_kernel_2d(ksize, sigma)

        im = _heat(axes[0, col], mine, f"sigma = {sigma}", annotate=False)
        fig.colorbar(im, ax=axes[0, col], fraction=0.046, pad=0.03)

        centre_row = mine[ksize // 2]
        x = np.arange(ksize) - (ksize - 1) / 2.0
        axes[1, col].plot(x, centre_row, "o-", ms=3, label="manual", color="#1f77b4")
        axes[1, col].plot(x, ref[ksize // 2], "--", lw=1.2, label="OpenCV", color="#d62728")
        axes[1, col].set_title(f"centre row, sigma={sigma}")
        axes[1, col].set_xlabel("offset from centre")
        axes[1, col].set_ylabel("weight")
        axes[1, col].grid(alpha=0.3)
        axes[1, col].legend(fontsize=7)

    fig.suptitle(
        f"Effect of sigma (kernel size fixed at {ksize}x{ksize})\n"
        "larger sigma -> flatter peak, heavier tail (stronger blur)",
        fontsize=11, fontweight="bold",
    )
    path = os.path.join(OUT_DIR, "02_sigma_effect.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# 图 3
def fig_size_effect(sigma: float = 2.0) -> str:
    """固定 σ，扫描核大小：并看支撑范围是否够±3σ原则。"""
    sizes = [3, 9, 21, 31]
    fig, axes = plt.subplots(2, len(sizes), figsize=(3.2 * len(sizes), 6.2))
    fig.subplots_adjust(hspace=0.45, wspace=0.3)

    for col, ksize in enumerate(sizes):
        mine = gaussian_kernel_2d(ksize, sigma)
        ref = opencv_kernel_2d(ksize, sigma)

        im = _heat(axes[0, col], mine, f"k = {ksize}x{ksize}", annotate=False)
        fig.colorbar(im, ax=axes[0, col], fraction=0.046, pad=0.03)

        x = np.arange(ksize) - (ksize - 1) / 2.0
        axes[1, col].plot(x, mine[ksize // 2], "-", lw=1.4, label="manual", color="#1f77b4")
        axes[1, col].plot(x, ref[ksize // 2], "--", lw=1.1, label="OpenCV", color="#d62728")
        axes[1, col].axvline(-3 * sigma, color="grey", ls=":", lw=1)
        axes[1, col].axvline(3 * sigma, color="grey", ls=":", lw=1)
        span = max((ksize - 1) / 2.0, 3 * sigma + 0.6)
        axes[1, col].set_xlim(-span, span)
        axes[1, col].set_title(f"centre row, k={ksize}")
        axes[1, col].set_xlabel("offset from centre")
        axes[1, col].grid(alpha=0.3)
        axes[1, col].legend(fontsize=7)

    fig.suptitle(
        f"Effect of kernel size (sigma fixed at {sigma})\n"
        "dotted lines = +/-3 sigma: beyond that the weight is negligible, "
        "so a kernel smaller than 6*sigma truncates the tail",
        fontsize=11, fontweight="bold",
    )
    path = os.path.join(OUT_DIR, "02_size_effect.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


#  main
def main() -> int:
    print("作业1 第2题：手写二维高斯核和OpenCV差异")
    print(f"numpy {np.__version__} | OpenCV {cv2.__version__}")

    results = [compare(k, s) for k, s in COMBOS]

    header = f"{'k':>3} {'sigma':>6} | {'sum(manual)':>12} {'sum(opencv)':>12} | {'max|diff|':>11} {'mean|diff|':>11} | {'对称性':>9} {'中心权重':>9}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['ksize']:>3} {r['sigma']:>6.2f} | {r['sum_mine']:>12.10f} {r['sum_ref']:>12.10f} | "
            f"{r['max_abs']:>11.2e} {r['mean_abs']:>11.2e} | {r['symmetry']:>9.2e} {r['center']:>9.4f}"
        )

    worst = max(r["max_abs"] for r in results)
    print()
    print(f"最大绝对误差: {worst:.3e}")
    if worst < 1e-12:
        print("结论: 手写核与 OpenCV 的结果在双精度浮点意义上完全一致（误差属于舍入级别）")
    else:
        print("结论: 存在差异")
    print()
    paths = []
    paths.append(fig_compare(results))
    paths.append(fig_sigma_effect())
    paths.append(fig_size_effect())
    for p in paths:
        print(f"[图] {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
