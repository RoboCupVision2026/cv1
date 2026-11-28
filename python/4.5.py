import os
import random
all_files=os.listdir("img")
random.shuffle(all_files)
for i in range(50):
    old_file=all_files[i] 
    new_file=old_file.replace(".png",".jpg") 
    old_path="img/"+old_file
    new_path="img/"+new_file
    os.rename(old_path, new_path)
print("已随机修改50个文件")
