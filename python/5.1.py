import random
with open("data.txt","w") as f:
    for i in range(10):
        a=random.randint(1, 100)
        b=random.randint(1, 100)
        c=random.randint(1, 100)
        f.write(str(a)+","+str(b)+","+str(c)+"\n")
col2_data=[]
with open("data.txt","r") as f:
    for line in f:
        line=line.strip() 
        parts=line.split(",")
        num=int(parts[1]) 
        col2_data.append(num) 
max_val=max(col2_data)
min_val=min(col2_data)
total=0
for n in col2_data:
    total=total+n
avg_val=total/len(col2_data)
col2_data.sort()
mid_index=len(col2_data) 
median_val=col2_data[mid_index]
print("第二列数据:",col2_data)
print("最大值:",max_val,"最小值:",min_val)
print("平均值:",avg_val,"中位数:",median_val)
