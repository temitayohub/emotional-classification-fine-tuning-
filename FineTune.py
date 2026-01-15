import pandas as pd
import torch
import torch.nn as nn
from collections import Counter
from pathlib import Path

from datasets import Dataset, Features, Value, ClassLabel, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# ------------------ Paths & constants ------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "emotion"

MODEL_CHECKPOINT = "distilbert-base-uncased"
CLASS_NAMES = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']
NUM_LABELS = len(CLASS_NAMES)

# ------------------ Model ------------------
def load_model():
    return AutoModelForSequenceClassification.from_pretrained(
        MODEL_CHECKPOINT,
        num_labels=NUM_LABELS
    )

# ------------------ Tokenizer ------------------
def load_tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)

# ------------------ Dataset ------------------
def load_datasets():
    train_df = pd.read_csv(DATA_DIR / "training.csv")
    val_df = pd.read_csv(DATA_DIR / "validation.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    features = Features({
        "text": Value("string"),
        "label": ClassLabel(names=CLASS_NAMES)
    })

    train_ds = Dataset.from_pandas(train_df, features=features)
    val_ds = Dataset.from_pandas(val_df, features=features)
    test_ds = Dataset.from_pandas(test_df, features=features)

    return DatasetDict({
        "train": train_ds,
        "validation": val_ds,
        "test": test_ds
    })

# ------------------ Tokenization ------------------
def tokenize_dataset(dataset, tokenizer):
    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=128
        )

    tokenized = dataset.map(tokenize, batched=True)

    # Trainer expects "labels"
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )

    return tokenized

# ------------------ Class weights ------------------
def compute_class_weights(tokenized_ds):
    labels = tokenized_ds["train"]["labels"]
    label_counts = Counter(labels)

    total_samples = len(labels)
    class_weights = []

    for i in range(NUM_LABELS):
        count = label_counts.get(i, 0)
        weight = total_samples / (NUM_LABELS * count) if count > 0 else 1.0
        class_weights.append(weight)

    class_weights = torch.tensor(class_weights, dtype=torch.float)

    # 🔥 CRITICAL: clamp weights
    class_weights = torch.clamp(class_weights, min=0.5, max=5.0)

    print("Clamped class weights:", class_weights)
    return class_weights

# ------------------ Metrics ------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(axis=-1)
    accuracy = (preds == labels).mean()
    return {"accuracy": accuracy}

# ------------------ Custom Trainer ------------------
class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights.to(self.model.device)

    def compute_loss(self, model, inputs, return_outputs=False,**kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss

# ------------------ Training ------------------
def run_fine_tuning(train_dataset, eval_dataset, tokenizer, model, class_weights):
    training_args = TrainingArguments(
        output_dir="models/emotion_model_weighted",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=5e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        num_train_epochs=2,
        weight_decay=0.01,
        max_grad_norm=1.0,
        load_best_model_at_end=True,
        report_to="none",
        save_safetensors=False
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    trainer.train()

    model.config.id2label = {i: label for i, label in enumerate(CLASS_NAMES)}
    model.config.label2id = {label: i for i, label in enumerate(CLASS_NAMES)}

    trainer.save_model("models/emotion_model_weighted")
    tokenizer.save_pretrained("models/emotion_model_weighted")

    return trainer
