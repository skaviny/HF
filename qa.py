from transformers import pipeline
from datasets import load_dataset

dataset = load_dataset("squad")

qa = pipeline(
    "question-answering",
    model="distilbert-base-cased-distilled-squad"
)

sample = dataset["train"][0]

result = qa(
    question=sample["question"],
    context=sample["context"]
)

print("QUESTION:", sample["question"])
print("ANSWER:", result["answer"])