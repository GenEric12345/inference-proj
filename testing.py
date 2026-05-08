from src.decode import decode
from src.encode import encode


ciphertext = encode("i am a dumbass and he is a huge piece of shit what is the meaning of life")
print(decode(ciphertext, False))