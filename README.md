-

# English → Yoruba Machine Translation (fine-tuning afri-mt5-base)

 **Project goal**
Fine-tune a pretrained mT5 model (`masakhane/afri-mt5-base`) to translate English text into Yoruba. This detailed README outlines dataset expectations, preprocessing, training, evaluation, and how to use the modularized code.

##  Project layout
- `src/`
  - `data_loader.py` — load and clean TSV/CSV and convert to Hugging Face `Dataset` splits
  - `preprocess.py` — tokenization and preprocessing helper
  - `model_init.py` — load tokenizer & model and move model to device
  - `train.py` — CLI training script using `Trainer`
  - `evaluate.py` — SacreBLEU evaluation helper
  - `inference.py` — simple translation helper for examples
- `requirements.txt` — dependency list
- `English_to_Yoruba_Text_translation.ipynb` — exploratory notebook used to derive scripts

##  Dataset format & preprocessing
- Expect an input TSV/CSV with columns `English` and `Yoruba`.
- Minimal preprocessing: drop missing rows, cast to string, reset index (already implemented in `src/data_loader.py`).
- Tokenization: `preprocess_function` creates tokenized inputs/labels using the project tokenizer (default `masakhane/afri-mt5-base`). Default max lengths are 64 tokens for both source and target.

##  Dependencies & install
Install the required packages into your environment:

```bash
pip install -r requirements.txt
```

Key packages: `transformers`, `datasets`, `torch`, `pandas`, `sacrebleu`, `evaluate`, `huggingface_hub`.

##  Training
Example command (from project root):

```bash
python -m src.train --train-file data/train.tsv --output-dir ./results --epochs 2 --batch-size 2
```

Options:
- `--test-file` — path to a held-out test set (if available)
- `--model-name` — default `masakhane/afri-mt5-base`
- `--push-to-hub` — if set, the trainer will push to Hugging Face hub after training

##  Evaluation
`src.evaluate.evaluate()` returns a SacreBLEU score for a prepared Hugging Face dataset whose rows contain `English` and `Yoruba`.

Example usage in Python:

```python
from src.data_loader import load_dataframe, clean_dataframe, to_hf_dataset
from src.evaluate import evaluate

# prepare test dataset
_df = clean_dataframe(load_dataframe('data/test.tsv'))
_, test_ds = to_hf_dataset(_df, test_size=0.0)
bleu = evaluate(model_name='./results', test_dataset=test_ds)
print('SacreBLEU:', bleu)
```

##  Inference
Use `src.inference.translate()` to translate a list of sentences.

```python
from src.inference import translate
print(translate(['How does photosynthesis work?'], model_name='./results'))
```

##  Notes & further improvements
- Use GPU when available for training/inference.
- For better evaluation, include chrF or learned metrics like BLEURT.
- Add logging, deterministic seeds, and unit tests for reproducibility.



```python
# Define the input text for translation (English sentence)
input_text_2 = "I am a boy"

# Use the model to predict the translation (English to Yoruba)
predictions_2 = model.predict([input_text_2])

# Print the prediction
print(f"Translated Text (Yoruba): {predictions_2[0]}")
```

#### Translated text: Okunrin ni mi.


The MT5 model is readily available on [hugging face](https://huggingface.co/google/mt5-small)
