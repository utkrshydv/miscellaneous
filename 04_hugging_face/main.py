# Use a pipeline as a high-level helper
from transformers import pipeline

# 1. Load the pipeline (Gemma 3n is natively multimodal, so this is correct)
pipe = pipeline("image-text-to-text", model="google/gemma-3n-E2B-it")

messages = [
    {
        "role": "user",
        "content": [
            # The pipeline needs to see this dictionary structure, not a string of it
            {"type": "image", "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/p-blog/candy.JPG"},
            {"type": "text", "text": "What animal is on the candy?"}
        ]
    },
]

# 2. Pass the messages directly. DO NOT use 'text='
# Adding max_new_tokens ensures it doesn't get stuck generating an infinite essay.
output = pipe(messages, max_new_tokens=50) 

print(output)
print("hi")