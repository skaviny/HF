from transformers import pipeline
from datasets import load_dataset

dataset = load_dataset("conll2003")

ner = pipeline(
    "ner",
    model="dslim/bert-base-NER",
    aggregation_strategy="simple"
)

text = "Elon Musk is the CEO of Tesla in the USA."

result = ner(text)
print(result)