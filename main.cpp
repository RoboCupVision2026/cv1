#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>
using namespace cv;
using namespace std;
// ==========================================<br/>// 任务 2: 手动实现二维高斯滤波核<br/>// ==========================================<br/>
Mat createGaussianKernel(int size, double sigma) {
    Mat kernel = Mat::zeros(size, size, CV_64F);
    int center = size / 2;
    double sum = 0.0;
    double pi = 3.14159265358979323846;
    for (int i = 0; i < size; ++i) {
        for (int j = 0; j < size; ++j) {
            int x = i - center;
            int y = j - center;
            // 二维高斯函数公式
            double value = (1.0 / (2.0 * pi * sigma * sigma))*exp(-(x * x + y * y) / (2.0 * sigma * sigma));
            kernel.at<double>(i, j) = value;
            sum += value;        }
    }
    // 归一化，保证权重和为 1
    kernel = kernel / sum;
    return kernel;
}
// ==========================================<br/>// 任务 4: 手动实现两种边界 Padding<br/>// ==========================================<br/>// 1. 零填充 (Zero Padding)<br/>
Mat padZero(const Mat& src, int padSize) {
    int rows = src.rows + 2 * padSize;
    int cols = src.cols + 2 * padSize;
    Mat dst = Mat::zeros(rows, cols, src.type());
    // 将原图拷贝到中心区域
    src.copyTo(dst(Rect(padSize, padSize, src.cols, src.rows)));
    return dst;
}
// 2. 镜像填充 (Reflect Padding)<br/>
Mat padReflect(const Mat& src, int padSize) {
    int rows = src.rows + 2 * padSize;
    int cols = src.cols + 2 * padSize;
    Mat dst = Mat::zeros(rows, cols, src.type());
    // 先将原图放入中心
    src.copyTo(dst(Rect(padSize, padSize, src.cols, src.rows)));
    // 处理左右两侧镜像
    for (int i = 0; i < padSize; ++i) {
        // 左侧
        src.col(padSize - i).copyTo(dst.col(i));
        // 右侧
        src.col(src.cols - 2 - i).copyTo(dst.col(padSize + src.cols + i));    }
    // 处理上下两侧镜像 (此时左右已经填充好，直接对行进行整体拷贝即可)
    for (int i = 0; i < padSize; ++i) {
        // 上方
        dst.row(padSize + padSize - i).copyTo(dst.row(i));
        // 下方
        dst.row(padSize + src.rows - 2 - i).copyTo(dst.row(padSize + src.rows + i));
    }
    return dst;
}
// ==========================================<br/>// 任务 3: 手动实现滤波操作 (二维卷积)<br/>// ==========================================<br/>
Mat manualFilter2D(const Mat& src, const Mat& kernel, bool useReflectPad) {
    int kSize = kernel.rows;
    int padSize = kSize / 2;
    // 边界填充
    Mat padded;
    if (useReflectPad) {
        padded = padReflect(src, padSize);
    }
    else {
        padded = padZero(src, padSize);
    }
    Mat dst = Mat::zeros(src.size(), CV_8UC1);
    // 手动遍历进行卷积 (注意：C++ 双重循环速度尚可，但大图依然会有延迟)<br/>
    for (int i = 0; i < src.rows; ++i) {
        for (int j = 0; j < src.cols; ++j) {
            double sum = 0.0;
            // 遍历滤波核
            for (int m = 0; m < kSize; ++m) {
                for (int n = 0; n < kSize; ++n) {
                    int pixel = padded.at<uchar>(i + m, j + n);
                    double weight = kernel.at<double>(m, n);
                    sum += pixel * weight;
                }
            }
            // 截断到 0-255
            dst.at<uchar>(i, j) = saturate_cast<uchar>(sum);
        }
    }
    return dst;
}
// 辅助函数：将小尺寸的滤波核放大以便可视化展示
Mat resizeKernelForVisualization(const Mat& kernel) {
    Mat normKernel;
    // 将浮点数核转为 0-255 方便显示
    normalize(kernel, normKernel, 0, 1, NORM_MINMAX);
    normKernel.convertTo(normKernel, CV_8UC1, 255.0);
    // 放大 30 倍
    Mat resized;
    resize(normKernel, resized, Size(), 30, 30, INTER_NEAREST);
    return resized;
}
int main() {
    // 读取图片，请确保当前目录下有一张 test.jpg
    Mat img = imread("test.jpg", IMREAD_GRAYSCALE);
    if (img.empty()) {
        cout << "Error: Could not load image. Please put a 'test.jpg' in current folder." << endl;
        return -1;
    }
    // 为了加快手动卷积速度，如果图片太大，我们缩小一下图片 (可选)
    if (img.rows > 512 || img.cols > 512) {
        resize(img, img, Size(512, 512));
    }
    // ---------------- 任务 2: 滤波核生成与对比 ----------------
    vector<int> sizes = {3, 5, 7};
    vector<double> sigmas = {0.5, 1.0, 2.0};
    for (int i = 0; i < 3; ++i) {
        int size = sizes[i];
        double sigma = sigmas[i];
        // 手动实现
        Mat manualK = createGaussianKernel(size, sigma);
        // OpenCV 自带生成
        Mat cvK1D = getGaussianKernel(size, sigma, CV_64F);
        Mat cvK2D = cvK1D * cvK1D.t(); // 一维核外积转二维
        // 检查差异
        double diff = norm(manualK, cvK2D, NORM_INF);
        cout << "Test Case " << i+1 << " (Size=" << size << ", Sigma=" << sigma << ")" << endl;
        cout << "Max difference between manual and OpenCV kernel: " << diff << endl;
        // 可视化展示
        Mat showManual = resizeKernelForVisualization(manualK);
        Mat showCV = resizeKernelForVisualization(cvK2D);
        // 拼接到一起展示
        Mat concat;
        hconcat(showManual, showCV, concat);
        imshow("Kernels (Left: Manual, Right: OpenCV) - Size " + to_string(size), concat);
        waitKey(0);
        destroyWindow("kernels (Left: Manual, Right: OpenCV) - Size " + to_string(size));
    }
    int padSize = 30;
    Mat zeroPadImg = padZero(img, padSize);
    Mat reflectPadImg = padReflect(img, padSize);
    // 为了不让窗口太大，缩小一下查看
    Mat showZero, showReflect;
    resize(zeroPadImg, showZero, Size(), 0.5, 0.5);
    resize(reflectPadImg, showReflect, Size(), 0.5, 0.5);
    imshow("Padding: Zero (Left) vs Reflect (Right)", [&]() {
        Mat concat; hconcat(showZero, showReflect, concat); return concat;
    }());
    waitKey(0);
    // ---------------- 任务 3: 图像滤波对比 ----------------<br/>
    Mat originalShow = img.clone();
    imshow("Original Image", originalShow);
    // 使用不同的核进行滤波
    for (int i = 0; i < 3; ++i) {
        int size = sizes[i];
        double sigma = sigmas[i];
        Mat kernel = createGaussianKernel(size, sigma);
        // 手动滤波 (使用镜像填充效果更好)
        Mat filteredImg = manualFilter2D(img, kernel, true);
        // 展示结果
        imshow("Filtered Image (Size=" + to_string(size) + ", Sigma=" + to_string(sigma) + ")", filteredImg);
        waitKey(0);
        destroyWindow("Filtered Image (Size=" + to_string(size) + ", Sigma=" + to_string(sigma) + ")");
    }
    cout << "All tasks finished successfully!" << endl;
    return 0;
}