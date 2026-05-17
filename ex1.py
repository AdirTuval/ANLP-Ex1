import argparse
import os
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
import evaluate
import wandb

MODEL_NAME = "bert-base-uncased"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_train_samples", type=int, required=True)
    parser.add_argument("--max_eval_samples", type=int, required=True)
    parser.add_argument("--max_predict_samples", type=int, required=True)
    parser.add_argument("--num_train_epochs", type=int, required=True)
    parser.add_argument("--lr", type=float, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--do_train", action="store_true")
    parser.add_argument("--do_predict", action="store_true")
    parser.add_argument("--model_path", type=str, default=None)
    return parser.parse_args()


def load_and_preprocess(args, tokenizer):
    dataset = load_dataset("nyu-mll/glue", "mrpc")

    def tokenize_fn(examples):
        return tokenizer(examples["sentence1"], examples["sentence2"], truncation=True)

    tokenized = dataset.map(tokenize_fn, batched=True)

    # Keep raw test data before stripping text columns (needed for predictions.txt)
    raw_predict_ds = tokenized["test"]
    if args.max_predict_samples != -1:
        raw_predict_ds = raw_predict_ds.select(range(args.max_predict_samples))

    columns_to_remove = ["sentence1", "sentence2", "idx"]
    tokenized = tokenized.remove_columns(columns_to_remove)
    tokenized.set_format("torch")

    train_ds = tokenized["train"]
    if args.max_train_samples != -1:
        train_ds = train_ds.select(range(args.max_train_samples))

    eval_ds = tokenized["validation"]
    if args.max_eval_samples != -1:
        eval_ds = eval_ds.select(range(args.max_eval_samples))

    predict_ds = tokenized["test"]
    if args.max_predict_samples != -1:
        predict_ds = predict_ds.select(range(args.max_predict_samples))

    return train_ds, eval_ds, predict_ds, raw_predict_ds


def compute_metrics(eval_pred):
    metric = evaluate.load("glue", "mrpc")
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)


def train(args, tokenizer, train_ds, eval_ds):
    wandb.init(
        project="anlp-ex1",
        name=f"ep{args.num_train_epochs}_lr{args.lr}_bs{args.batch_size}",
        config={
            "epochs": args.num_train_epochs,
            "lr": args.lr,
            "batch_size": args.batch_size,
        },
    )

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    model_save_path = args.model_path if args.model_path else "./model"

    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        logging_strategy="steps",
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        report_to="wandb",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    eval_results = trainer.evaluate()
    eval_acc = eval_results["eval_accuracy"]

    trainer.save_model(model_save_path)

    with open("res.txt", "a") as f:
        f.write(
            f"epoch_num: {args.num_train_epochs}, lr: {args.lr}, "
            f"batch_size: {args.batch_size}, eval_acc: {eval_acc:.4f}\n"
        )

    wandb.finish()


def predict(args, tokenizer, predict_ds, raw_predict_ds):
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path)
    model.eval()

    trainer = Trainer(
        model=model,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    output = trainer.predict(predict_ds)
    pred_labels = np.argmax(output.predictions, axis=-1)

    if os.path.exists("predictions.txt"):
        raise FileExistsError("predictions.txt already exists. Move or rename it before running prediction.")

    with open("predictions.txt", "w") as f:
        for i, label in enumerate(pred_labels):
            s1 = raw_predict_ds[i]["sentence1"]
            s2 = raw_predict_ds[i]["sentence2"]
            f.write(f"{s1}###{s2}###{label}\n")


def main():
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds, eval_ds, predict_ds, raw_predict_ds = load_and_preprocess(args, tokenizer)

    if args.do_train:
        train(args, tokenizer, train_ds, eval_ds)

    if args.do_predict:
        predict(args, tokenizer, predict_ds, raw_predict_ds)


if __name__ == "__main__":
    main()
