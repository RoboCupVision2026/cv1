# 二维高斯滤波与图像边界填充

计算机视觉实验 · 学号 2253624140

[查看实验代码与运行结果](hw2_cv1_2253624140.ipynb) · [下载实验报告](report.docx)

本实验用 NumPy 手写二维高斯核、零填充、边缘复制填充和逐像素滤波。OpenCV 用于生成参照核，Matplotlib 用于绘图，Pillow 用于按比例缩小输入照片。

## 运行方法

实验环境为 Ubuntu 22.04、Python 3.10.12、OpenCV 5.1.0、NumPy 2.2.6 和 Matplotlib 3.10.9。

将原始照片 `test.jpg` 和 Notebook 放在同一目录。在该目录打开终端，首次运行时执行以下命令。

```bash
sudo apt update
sudo apt install python3-venv
python3 -m venv venv
source venv/bin/activate
python -m pip install numpy opencv-python matplotlib "Pillow>=9.1" notebook ipykernel
jupyter notebook hw2_cv1_2253624140.ipynb
```

选择 Python 3 内核，按顺序运行全部单元。滤波函数会调用前面定义的边缘复制函数。程序会创建 `results/` 目录，重新运行会更新其中的同名图片。

## 结果与分析

### 高斯核验证

| 核大小 | 标准差 σ | 与 OpenCV 参照核的最大绝对误差 |
| --- | ---: | ---: |
| 3×3 | 1 | 1.387779 × 10⁻¹⁷ |
| 5×5 | 1 | 1.387779 × 10⁻¹⁷ |
| 9×9 | 1 | 6.938894 × 10⁻¹⁸ |
| 9×9 | 3 | 6.938894 × 10⁻¹⁸ |

四组核的权重和均接近 1，均通过 `np.allclose` 检验。[查看权重和误差热力图](results/05_gaussian_kernel_comparison.png) · [查看三维曲面](results/06_gaussian_3d.png)

### 边界填充

在原图四周各填充 307 个像素。零填充产生黑框，边缘复制将边界颜色向外延伸。[查看两种填充效果](results/07_padding_comparison.png)

### 高斯模糊

滤波使用同一张宽 384、高 512 像素的输入图像，按核半径复制边界。固定 σ = 1 时，5×5 和 9×9 两组结果很接近。固定核大小为 9×9，σ 增至 3 后，树枝和人物的边缘变软，地面落叶的纹理明显减少。

![输入图像及四组高斯模糊结果](results/08_gaussian_blur.png)
