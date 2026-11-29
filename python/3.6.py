if __name__ == "__main__":
    list = list(range(1000)) 
    for idx in reversed(range(len(list))):
        if my_list[idx] % 2 == 1:
            list.pop(idx)       
    print(len(list))
