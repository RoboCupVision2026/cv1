import random
lines_count=int(input("请输入行数: "))
f=open("test.txt","w")
for i in range(lines_count):
    line_text=""
    for j in range(10):
        letter=chr(random.randint(65, 90))
        line_text=line_text+letter
    f.write(line_text+"\n")
f.close()
old_file=open("test.txt","r")
new_file=open("copy_test.txt","w")
for line in old_file:
    new_file.write(line)
old_file.close()
new_file.close()
with open("test.txt", "r") as f_read:
    with open("copy_test.txt", "w") as f_write:
        for line in f_read:
            f_write.write(line) 
print("copy_test.txt 复制完成")
