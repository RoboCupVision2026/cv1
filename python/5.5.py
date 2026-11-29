import os
import random
i=int(input("建几个文件: "))
j=int(input("每个文件写几行: "))
if os.path.exists("test")==False:
    os.mkdir("test")
for num in range(i):
    file_name="test/文件"+str(num)+".txt"
    f=open(file_name, "w")
    for line in range(j):
        f.write("abcde\n") 
    f.close()
all_names=os.listdir("test")
for name in all_names:
    old_path="test/"+name
    f = open(old_path,"r")
    lines=f.readlines()   
    f=open(old_path,"w")
    for line in lines:
        line=line.replace("\n", "")
        f.write(line+"python\n") 
    new_path=old_path+"-python" 
    os.rename(old_path,new_path)
print("已创建")
