from transformers import pipeline
from datasets import load_dataset

dataset = load_dataset("cnn_dailymail", "3.0.0")

summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

text = dataset["train"][0]["article"]

summary = summarizer(text[:1000], max_length=100, min_length=30)
print(summary[0]["summary_text"])