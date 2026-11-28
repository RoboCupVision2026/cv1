count=0
for i in range(1,5):
    for j in range(1,5):
        for k in range(1,5):
            if(i!=j)and(j!=k)and(k!=i):
                num=i*100+j*10+k
                print(num)
                count=count+1
print("这样的三位数有",count,"个")
