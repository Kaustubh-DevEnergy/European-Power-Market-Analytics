a = 2
b = 3
c = 4

x = a + b + c
y = a * b 
z = c

result1 = x == y or x == z
result2 = x > y
result3 = y < z

result4 = result1 or result2 or result3
result5 = result1 and result4

print('x = ' ,float(x))
print('y = ' ,float(y))
print('z = ' ,float(z))
print('result1 = ' ,result1)
print('result2 = ' ,result2)
print('result3 = ' ,result3)
print('result4 = ' ,result4)
print('result5 = ' ,result5)

