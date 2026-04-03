from transformers import pipeline
from datasets import load_dataset

dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

generator = pipeline(
    "text-generation",
    model="gpt2"
)

prompt = dataset["train"][0]["text"]

result = generator(prompt[:100], max_length=50)
print(result[0]["generated_text"])