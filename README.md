# 计算机视觉作业 1

这次作业包含四部分：

1. 在 Ubuntu 上安装 Python 和 OpenCV 环境
2. 手动实现二维高斯滤波核，并和 OpenCV 生成的核比较
3. 手动实现滤波，用不同大小、不同 sigma 的高斯核做模糊
4. 手动实现 zero padding 和 reflect padding

测试图 `test_image.png` 是我用 Pillow 画的，尺寸是 640x480，没有使用网上的图片。

## 1. Ubuntu 环境安装

在 Ubuntu 里进入这个文件夹，执行：

```bash
bash setup_ubuntu.sh
```

脚本会做这些事：

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-pip python3-venv

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

依赖装在虚拟环境里，没有直接装到系统 Python。`requirements.txt` 里用的是 `opencv-python-headless`，因为这次只用到 OpenCV 生成高斯核和读取版本号，不需要弹窗显示窗口。如果已经装了普通的 `opencv-python`，代码也能直接用。

安装完成后可以检查一下：

```bash
python check_env.py
```

看到 `环境检查通过` 就说明 Python、OpenCV、NumPy 和 Matplotlib 都正常。

## 2. 二维高斯滤波核

二维高斯函数是：

```
G(x, y) = exp(-(x^2 + y^2) / (2 * sigma^2))
```

在 `core.py` 的 `gaussian_kernel` 里，先取以中心为原点的坐标，按上面的式子算出核，再除一遍总和做归一化。

和 OpenCV 对比时，用的是 `cv2.getGaussianKernel(size, sigma)` 得到的一维核，再和它自己相乘得到二维核。选了 3 组参数：

| 核大小 | sigma | 和 OpenCV 的最大绝对误差 |
| --- | --- | --- |
| 5x5 | 1.0 | 1.735e-18 |
| 9x9 | 2.0 | 6.939e-18 |
| 15x15 | 4.0 | 3.469e-18 |

误差在 1e-18 左右，只是浮点数计算顺序不同带来的，两个核看起来是一样的。

![高斯核对比](results/kernel_comparison.png)

## 3. 高斯模糊

滤波在 `core.py` 的 `filter2d` 里实现：先给图像加边界，然后把高斯核盖到每个像素上，对应位置相乘再相加。`task3_gaussian_blur.py` 里没有 import OpenCV，也没有调用 OpenCV 的滤波函数。

用了 5 组参数：

| 核大小 | sigma |
| --- | --- |
| 3x3 | 0.6 |
| 7x7 | 1.5 |
| 11x11 | 3.0 |
| 21x21 | 5.0 |
| 31x31 | 9.0 |

图中的边缘、篱笆和草地细线可以用来观察模糊程度。核变大、sigma 变大以后，细节会慢慢消失，但画面的整体亮度基本不变。

![高斯模糊对比](results/blur_comparison.png)

## 4. 边界 padding

在 `core.py` 的 `pad_image` 里手动实现了两种 padding：

- zero padding：边界外面补 0，显示出来就是一圈黑色
- reflect padding：以边界为轴做镜像，边界像素不重复

为了能看清，上面一排把补边长度设成了 24。下面一排用 25x25 的均值核做滤波，对比两种 padding 对边缘的影响。zero padding 会让图像边缘变暗，reflect padding 的边缘会自然一些。两种方式在图像中间的滤波结果是一样的，所以差值只出现在边缘。

![padding 对比](results/padding_comparison.png)

## 代码文件和运行方法

| 文件 | 作用 |
| --- | --- |
| `core.py` | 手写高斯核、padding、滤波 |
| `make_test_image.py` | 生成测试图 |
| `task2_gaussian_kernel.py` | 任务 2，和 OpenCV 对比高斯核 |
| `task3_gaussian_blur.py` | 任务 3，高斯模糊对比 |
| `task4_padding.py` | 任务 4，两种 padding |
| `run_all.py` | 一次跑完所有任务 |
| `check_env.py` | 查看环境版本 |

在虚拟环境里执行：

```bash
python run_all.py
```

结果会重新生成到 `results/` 里。只想跑某一个任务时，单独执行对应的 `task*.py` 也可以。
