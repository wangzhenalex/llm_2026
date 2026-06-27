import hashlib


md5 = hashlib.md5()
md5.update('1'.encode())
print(md5.hexdigest())