#高斯滤波函数
import numpy as np
from padding import padding

def gaussian_filter(image,kernel,mode):

    #firstly get the height and width
    height,width = image.shape[:2]

    #secondly get the kernel size
    size = kernel.shape[0]

    #thirdly get pad
    pad = size // 2

    #padding
    padded = padding(image,pad,mode)

    output = np.zeros(image.shape,dtype = np.float64)


    for i in range(height):
        for j in range(width):

            region = padded[i:i+size,j:j+size]

            if image.ndim == 2:
                output[i,j] = np.sum(region*kernel)
            else:
                for c in range(image.shape[2]):
                    output[i,j,c] = np.sum(
                        region[:,:,c] * kernel
                    )
    output = np.clip(np.rint(output),0,255)
    output = output.astype(np.uint8)

    return output