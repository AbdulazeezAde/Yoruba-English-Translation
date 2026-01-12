"""Simple inference utilities for translating English text to Yoruba using the fine-tuned model."""
from .model_init import load_model_and_tokenizer


def translate(texts, model_name="./results", max_length: int = 64):
    tokenizer, model, device = load_model_and_tokenizer(model_name)
    model.to(device)
    results = []
    for text in texts:
        input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        output_ids = model.generate(input_ids, max_length=max_length)
        pred = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        results.append(pred)
    return results


if __name__ == "__main__":
    examples = [
        "Photosynthesis is the process by which plants make their own food using sunlight.",
        "DNA sequencing technology has advanced rapidly in recent years.",
    ]
    out = translate(examples)
    for s, o in zip(examples, out):
        print("English:", s)
        print("Yoruba:", o)
        print("-" * 40)
