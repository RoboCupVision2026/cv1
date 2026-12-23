"""检查环境有没有装好。"""

import platform
import sys

import cv2
import matplotlib
import numpy


def main():
    print("系统:", platform.platform())
    print("Python:", sys.version.split()[0])
    print("OpenCV:", cv2.__version__)
    print("NumPy:", numpy.__version__)
    print("Matplotlib:", matplotlib.__version__)
    print("环境检查通过")


if __name__ == "__main__":
    main()
