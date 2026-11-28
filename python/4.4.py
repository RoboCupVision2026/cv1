import os
import random
import string
folder_name = "img"
for i in range(100):
    filename="".join(random.choices(string.ascii_letters, k=4))+".png"
    file_path=os.path.join(folder_name,filename)
    with open(file_path,"w") as f:
        pass 
print("已创建100个png文件")
