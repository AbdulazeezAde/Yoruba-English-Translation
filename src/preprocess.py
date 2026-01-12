"""Preprocessing helpers: tokenization wrapper for seq2seq fine-tuning."""
from transformers import PreTrainedTokenizerBase
from typing import Callable, Dict


class Preprocessor:
    def __init__(self, tokenizer: PreTrainedTokenizerBase, max_source_length: int = 64, max_target_length: int = 64):
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

    def preprocess_function(self, examples: Dict[str, list]) -> Dict[str, list]:
        inputs = examples["English"]
        targets = examples["Yoruba"]
        model_inputs = self.tokenizer(inputs, max_length=self.max_source_length, truncation=True, padding=True)
        labels = self.tokenizer(targets, max_length=self.max_target_length, truncation=True, padding=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs


def get_preprocess_function(tokenizer: PreTrainedTokenizerBase, max_source_length: int = 64, max_target_length: int = 64) -> Callable:
    pre = Preprocessor(tokenizer, max_source_length, max_target_length)
    return pre.preprocess_function
