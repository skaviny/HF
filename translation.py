from transformers import pipeline
from datasets import load_dataset

dataset = load_dataset("opus_books", "en-fr")

translator = pipeline(
    "translation_en_to_fr",
    model="Helsinki-NLP/opus-mt-en-fr"
)

text = "Machine learning is transforming the world."

result = translator(text)
print(result[0]["translation_text"])