"""Model and tokenizer initialization utilities."""
from transformers import MT5Tokenizer, MT5ForConditionalGeneration
import torch


def load_model_and_tokenizer(model_name: str = "masakhane/afri-mt5-base", device: str = None):
    """Load tokenizer and model, move model to `device` if provided or auto-detect."""
    tokenizer = MT5Tokenizer.from_pretrained(model_name)
    model = MT5ForConditionalGeneration.from_pretrained(model_name)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device
