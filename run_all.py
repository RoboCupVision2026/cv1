"""一次跑完三个任务。"""

from make_test_image import make_test_image
from task2_gaussian_kernel import main as task2
from task3_gaussian_blur import main as task3
from task4_padding import main as task4


def main():
    print("========== 生成测试图 ==========")
    make_test_image()
    print("\n========== 任务 2 ==========")
    task2()
    print("\n========== 任务 3 ==========")
    task3()
    print("\n========== 任务 4 ==========")
    task4()


if __name__ == "__main__":
    main()
