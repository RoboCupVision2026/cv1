# CV1 | Gaussian Filtering and Image Padding

本项目基于 Python 和 NumPy，手动实现二维高斯核生成、高斯滤波以及两种图像边界填充算法，并通过数值验证与可视化实验，分析不同参数对图像处理结果的影响。

## 1. 项目结构

```text
cv1/
├── task1/                  # 高斯核生成与验证
│   ├── gaussian.py
│   ├── main.py
│   └── results/
├── task2/                  # 高斯滤波
│   ├── filtering.py
│   ├── main.py
│   └── results/
├── task3/                  # 边界填充
│   ├── padding.py
│   ├── main.py
│   └── results/
├── images/                 # 实验图片
├── requirements.txt
└── README.md
```

## 2. Task 1 — Gaussian Kernel

### 算法原理

根据二维高斯函数计算各位置的权重。

$$
G(x,y)=\frac{1}{2\pi\sigma^2}
e^{-\frac{x^2+y^2}{2\sigma^2}}
$$

以矩阵中心为坐标原点，计算各位置的高斯函数值，
再对矩阵进行归一化，使所有权重之和为 1。

利用高斯函数的可分离性，通过 OpenCV 生成一维
高斯核并计算其外积，得到二维参考高斯核。

### 实验结果

| Kernel Size | σ | Manual Sum | OpenCV Sum | Max Absolute Error |
|---|---:|---:|---:|---:|
| 3×3 | 1 | 1.00000000 | 1.00000000 | 1.39e-17 |
| 7×7 | 1 | 1.00000000 | 1.00000000 | 1.39e-17 |
| 7×7 | 2 | 1.00000000 | 1.00000000 | 6.94e-18 |
| 15×15 | 3 | 1.00000000 | 1.00000000 | 6.94e-18 |

![Gaussian Kernel Comparison](task1/results/kernel_comparison.png)

### 实验分析

四组实验中，手动实现与 OpenCV 生成的高斯核最大绝对
误差均小于 1e-16，计算结果在浮点运算精度范围内一致。

固定 σ 时，增大核尺寸可以扩大采样范围，但距离中心
较远的位置权重较小。固定核尺寸时，增大 σ 会使权重
分布更加分散，降低中心像素的相对权重。

## 3. Task 2 — Gaussian Filtering

### 算法原理

复用 Task 1 生成的高斯核与 Task 3 实现的边界复制填充，
通过滑动窗口对邻域像素进行加权求和。

采用 NumPy 数组切片实现向量化计算，分别处理 RGB
三个颜色通道，未调用 OpenCV 的滤波函数。

### 实验参数

| Group | Kernel Size | σ |
|---|---|---:|
| A | 5×5 | 1 |
| B | 15×15 | 1 |
| C | 15×15 | 5 |
| D | 31×31 | 10 |

### 实验结果

第一行展示完整图片，第二行展示相同位置的局部放大结果。
所有实验均使用同一张等比例缩放后的输入图片。

![Gaussian Filtering Comparison](task2/results/filter_comparison.png)

### 实验分析

通过控制变量法研究核尺寸与 σ 对滤波效果的影响。

- A、B 组：固定 σ，增大核尺寸后，由于新增区域的权重
  较小，模糊程度变化有限。
- B、C 组：固定核尺寸，增大 σ 后，外围像素对计算结果
  的贡献增加，图像细节进一步平滑。
- D 组：较大的核尺寸与 σ 使更多邻域像素参与有效计算，
  图像边缘与纹理细节明显弱化。

实验表明，高斯滤波的实际模糊程度由核尺寸与 σ 共同决定，
单纯增大核尺寸并不一定能够显著增强模糊效果。

## 4. Task 3 — Image Padding

### 算法原理

为解决滤波过程中图像边缘邻域不完整的问题，
手动实现以下两种边界填充方式。

| Method | Implementation |
|---|---|
| Zero Padding | 使用零值填充图像外围区域 |
| Replicate Padding | 将越界坐标映射到最近的合法边界坐标 |

两种方法均通过数组操作实现，未调用 OpenCV 填充函数
或 NumPy 内置的 padding 函数。

### 实验结果

![Padding Comparison](task3/results/padding_comparison.png)



## 5. 运行方法

Python 3.10

安装依赖：

```bash
pip install -r requirements.txt
```

在项目根目录分别运行：

```bash
python task1/main.py
python -m task2.main
python task3/main.py
```
即可看到对应题目的运行结果
