from transformers import pipeline
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
import time
import re
from collections import Counter


# SCORING CODE BELOW (LEVEL 3)

def score_text(prompt, generated_text):
    score = 0
    prompt_words = set(prompt.lower().split())          
    output_words = set(generated_text.lower().split())
    overlap = prompt_words.intersection(output_words)  # Common words for relevancy score

    if generated_text.strip().endswith((".","!","?")):   # Checks for correct punctuation at end of sentence
        score = score + 10
    else:
        score = score - 10

    if len(set(generated_text.split())) / len(generated_text.split()) > 0.7:  # Checks for how many unique words are used
        score = score + 15
    else: 
        score = score - 10

    if not re.search(r"\s{2,}", generated_text) and not re.search(r"[^\w\s][^\s]", generated_text): # Checks for correct grammar
        score = score + 25

    if len(overlap) >= 2:
        score += 20
    elif len(overlap) == 1:
        score += 10

    
    sentences = re.split(r'[.!?]', generated_text)                                               # Checks sentence length for fluency
    avg_length = sum(len(s.split()) for s in sentences if s.strip()) / max(len(sentences), 1)
    if avg_length > 5:
        score = score + 20
    else:
        score = score + 10
 

    word_counts = Counter(generated_text.lower().split())  # Penalises for overuse of same word
    most_common = word_counts.most_common(1)[0]
    if most_common[1] > 5:
        score -= 10

    if score < 0:
        score = 0
    return score



generator = pipeline('text-generation', model='distilgpt2')

prompts = [
    "I like eating a lot of food",
    "There is no reason why",
    "They love to talk about",
    "We rather use AI",
    "The only way to make money is"
]

resultFile = open("level3/scoreresults.txt", "w", encoding = "utf-8")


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
    resultFile.write(f"Score: {score_text(prompt, generated_text)}\n")
    
    print(f"\nPrompt: {prompt}")
    print(f"Generated: {generated_text}")
    print(f"Token count: {token_count}")
    print((f"Time taken:: {generation_time:.3f}\n"))
    print(f"Score: {score_text(prompt, generated_text)}")
    print("-" * 50)
    
resultFile.close()




