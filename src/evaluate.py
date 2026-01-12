"""Evaluation utilities: compute SacreBLEU on a given dataset."""
import sacrebleu
from .model_init import load_model_and_tokenizer


def evaluate(model_name: str, test_dataset, tokenizer=None, model=None, device=None, max_length: int = 64):
    if tokenizer is None or model is None:
        tokenizer, model, device = load_model_and_tokenizer(model_name)

    model.to(device)
    predictions = []
    references = []
    for example in test_dataset:
        input_text = example["English"]
        target_text = example["Yoruba"]
        input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
        output_ids = model.generate(input_ids, max_length=max_length)
        pred_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        predictions.append(pred_text)
        references.append(target_text)

    list_of_references = [references]
    bleu = sacrebleu.corpus_bleu(predictions, list_of_references)
    return bleu.score


if __name__ == "__main__":
    # Example usage (requires creating a test_dataset before calling)
    print("This module contains evaluate(); call it from scripts with a prepared test dataset.")