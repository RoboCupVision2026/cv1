from pathlib import Path

from PIL import Image

from make_test_image import make_test_image
from task2_gaussian_kernel import main as task2
from task3_gaussian_blur import main as task3
from task4_padding import main as task4

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"


def make_overview():
    names = [
        "kernel_comparison.png",
        "blur_comparison.png",
        "padding_comparison.png",
    ]
    width = 1600
    images = []
    for name in names:
        image = Image.open(RESULT_DIR / name).convert("RGB")
        height = round(image.height * width / image.width)
        images.append(image.resize((width, height), Image.Resampling.LANCZOS))

    gap = 24
    total_height = sum(image.height for image in images) + gap * (len(images) - 1)
    canvas = Image.new("RGB", (width, total_height), "white")
    y = 0
    for image in images:
        canvas.paste(image, (0, y))
        y += image.height + gap
    output = BASE_DIR / "cv1_pic.png"
    canvas.save(output)
    print(f"已儲存：{output}")


def main():
    print("========== 產生測試圖 ==========")
    make_test_image()
    print("\n========== 任務 2 ==========")
    task2()
    print("\n========== 任務 3 ==========")
    task3()
    print("\n========== 任務 4 ==========")
    task4()
    print("\n========== 效果圖 ==========")
    make_overview()


if __name__ == "__main__":
    main()
