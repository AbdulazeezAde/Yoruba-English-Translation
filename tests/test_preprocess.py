"""Simple smoke test for data loading and preprocessing."""
from src.data_loader import clean_dataframe, to_hf_dataset
from src.preprocess import get_preprocess_function
from src.model_init import load_model_and_tokenizer
import pandas as pd


def create_sample_df():
    data = {
        "English": [
            "Photosynthesis is the process by which plants make food.",
            "DNA sequencing technology has advanced rapidly.",
        ],
        "Yoruba": [
            "Photosynthesis jẹ ilana ti awọn ohun ọgbin ṣe ounjẹ wọn.",
            "Imọ-ẹrọ ipasẹ DNA ti ni ilọsiwaju ni kiakia.",
        ],
    }
    return pd.DataFrame(data)


if __name__ == "__main__":
    df = create_sample_df()
    df = clean_dataframe(df)
    train_ds, test_ds = to_hf_dataset(df, test_size=0.5)

    tokenizer, _, _ = load_model_and_tokenizer("masakhane/afri-mt5-base")
    preprocess_fn = get_preprocess_function(tokenizer)

    tokenized = train_ds.map(preprocess_fn, batched=True)
    print("Columns in tokenized dataset:", tokenized.column_names)
    assert "labels" in tokenized.column_names, "labels not found in tokenized dataset"
    print("Preprocessing smoke test passed.")
