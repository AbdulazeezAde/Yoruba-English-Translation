"""Training script for fine-tuning afri-mt5-base on English->Yoruba data.

Example usage:
python -m src.train --train-file data/train.tsv --test-file data/test.tsv --output-dir ./results
"""
import argparse
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from .data_loader import load_dataframe, clean_dataframe, to_hf_dataset
from .model_init import load_model_and_tokenizer
from .preprocess import get_preprocess_function


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", required=True, help="Path to training TSV/CSV")
    parser.add_argument("--test-file", required=False, help="Path to test TSV/CSV")
    parser.add_argument("--model-name", default="masakhane/afri-mt5-base")
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    # Load and prepare data
    df = load_dataframe(args.train_file)
    df = clean_dataframe(df)
    train_ds, test_ds = to_hf_dataset(df, test_size=0.1)
    if args.test_file:
        df_test = load_dataframe(args.test_file)
        df_test = clean_dataframe(df_test)
        _, test_ds = to_hf_dataset(df_test, test_size=0.0)

    # Model and tokenizer
    tokenizer, model, device = load_model_and_tokenizer(args.model_name)

    # Preprocessing
    preprocess_fn = get_preprocess_function(tokenizer)
    tokenized_train = train_ds.map(preprocess_fn, batched=True)
    tokenized_test = test_ds.map(preprocess_fn, batched=True)

    # Data collator and training args
    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        save_total_limit=2,
        logging_dir="./logs",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(args.output_dir)

    if args.push_to_hub:
        trainer.push_to_hub("English-Yoruba-translation")


if __name__ == "__main__":
    main()
