num=int(input("请输入: "))
count=0
if num==0:
    print(0)
    print("这是1位数")
else:
    while num>0:
        a=num % 10
        print(a,end=" ")
        num = num // 10
        count = count+1
    print("这是", count, "位数")
