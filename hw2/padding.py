#补充边

import numpy as np

def reflect_index(index,length):
    if length == 1:
        return 0

    while index<0 or index>=length:
        if index < 0:
            index = -index
        else:
            index = 2*length-index-2

    return index

#padding offers 2 mode : edge / reflect
def padding(image,pad,mode):

    height,width = image.shape[:2] #获取height and width

    #2 padding ways

    #构建待填充的矩阵
    padded = np.zeros(
        (height + 2*pad,width +2 *pad) + image.shape[2:],dtype=image.dtype
    )

    for i in range(height + 2*pad):
        for j in range(width + 2*pad):

            y = i - pad
            x = j - pad

            if mode == "edge":
                y = max(0,min(y,height -1))
                x = max(0,min(x,width - 1))

            elif mode == "reflect":
                y = reflect_index(y,height)
                x = reflect_index(x,width)

            padded[i,j] = image[y,x]

    return padded