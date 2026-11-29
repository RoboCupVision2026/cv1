with open("test.txt","r") as f1:
    with open("copy_test.txt"，"r") as f2:
        line_number=1
        for line1,line2 in zip(f1, f2):
            if line1!=line2:
                print("第",line_number,"行不一样")
            line_number=line_number+1
