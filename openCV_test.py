import cv2
import matplotlib.pyplot as plt
size_list = [3,5,3]
sigma_list = [1,2,3]
for size, sigma in zip(size_list, sigma_list):
    cv_kernel_1d = cv2.getGaussianKernel(size, sigma)
    cv_kernel_2d = cv_kernel_1d.dot(cv_kernel_1d.T)
    print(cv_kernel_2d)
    plt.imshow(cv_kernel_2d, cmap='gray')
    plt.title(f"OpenCV Kernel (Size:{size}, Sigma:{sigma})")
    plt.colorbar()
    plt.show()