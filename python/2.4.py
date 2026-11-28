num = int(input("请输入一个正整数: "))
original_num = num
new_num = 0
if num == 0:
    new_num = 0
else:
    while num > 0:
        a = num % 10
        new_num = new_num * 10 + a
        num = num // 10
if original_num == new_num:
    print("这是回文数")
else:
print("这不是回文数")
