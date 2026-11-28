class Person:
    def __init__(self, name, age, gender):
        self.name=name
        self.age=age
        self.gender=gender
    def personInfo(self):
        print("姓名:",self.name,"年龄:",self.age,"性别:",self.gender)
class Student(Person):
    def __init__(self,name,age,gender,college,class_name):
        super().__init__(name, age, gender)
        self.college=college
        self.class_name=class_name
    def personInfo(self):
        super().personInfo()
        print("学院:",self.college,"班级:",self.class_name)
    def __str__(self):
        return"学生信息：姓名:"+self.name+"年龄:"+str(self.age)+"学院:"+self.college
p1=Person("张三",45,"男")
print("爸爸的自我介绍")
p1.personInfo()
s1 = Student("张小明",18,"男","管理学院","管理2班")
print("儿子的自我介绍")
s1.personInfo()
print(s1)
