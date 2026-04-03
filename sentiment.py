from transformers import pipeline
from datasets import load_dataset

dataset = load_dataset("imdb")

classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)

text = dataset["train"][0]["text"]

result = classifier(text[:500])
print("TEXT:", text[:200])
print("RESULT:", result)