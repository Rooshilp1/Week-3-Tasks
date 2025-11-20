from transformers import pipeline
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
import time


generator = pipeline('text-generation', model='distilgpt2')

prompts = [
    "I like eating a lot of food",
    "There is no reason why",
    "They love to talk about",
    "We rather use AI",
    "The only way to make money is"
]

resultFile = open("level2/results.txt", "w", encoding = "utf-8")


for prompt in prompts:
    start = time.time()
    output = generator(prompt, max_length=10, temperature = 1.5, top_k = 100)
    end = time.time()
    generated_text = output[0]['generated_text']
    generation_time = end - start
    token_count = len(tokenizer.encode(generated_text))
    
    resultFile.write(f"\nPrompt: {prompt}\n")
    resultFile.write(f"Generated: {generated_text}\n")
    resultFile.write("-" * 50 + "\n")
    resultFile.write(f"Time taken:: {generation_time:.3f}\n")
    resultFile.write(f"Token count: {token_count}\n")   
    
    print(f"\nPrompt: {prompt}")
    print(f"Generated: {generated_text}")
    print(f"Token count: {token_count}")
    print((f"Time taken:: {generation_time:.3f}\n"))
    print("-" * 50)
    
resultFile.close()

