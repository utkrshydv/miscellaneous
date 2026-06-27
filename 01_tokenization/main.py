import tiktoken

enc = tiktoken.encoding_for_model("gpt-4o")
text = "Hey There! My name is Utkarsh Yadav"

tokens = enc.encode(text)
print("Tokens: ", tokens)

decoded_text = enc.decode([25216, 3274, 0, 3673, 1308, 382, 21952, 10428, 1116, 865, 110810])
print("Decoded text: ", decoded_text)