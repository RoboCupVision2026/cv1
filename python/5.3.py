f=open("test.txt","r")
all_text=f.read() 
f.close()
new_text="python\n"+all_text+"python"
f=open("test.txt","w")
f.write(new_text)
f.close()
print("已修改")
