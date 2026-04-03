from transformers import pipeline
from datasets import load_dataset

dataset = load_dataset("ag_news")

classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

text = dataset["train"][0]["text"]

labels = ["sports", "politics", "technology", "business"]

result = classifier(text, candidate_labels=labels)

print("TEXT:", text)
print("PREDICTION:", result["labels"][0])