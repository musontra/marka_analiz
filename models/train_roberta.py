import pandas as pd
import torch
import torch.nn as nn
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

class SentimentDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=128):
        self.texts = df['text'].tolist()
        self.labels = df['label'].tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

class WeightedTrainer(Trainer):
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = nn.CrossEntropyLoss(weight=self.class_weights)(logits, labels)
        return (loss, outputs) if return_outputs else loss

def train():
    print("Veri yükleniyor...")
    train_df = pd.read_csv("data/train.csv")
    val_df = pd.read_csv("data/val.csv")

    train_df = train_df.dropna(subset=['text', 'label'])
    val_df = val_df.dropna(subset=['text', 'label'])
    train_df['text'] = train_df['text'].astype(str)
    val_df['text'] = val_df['text'].astype(str)

    print(f"Train: {len(train_df)} | Val: {len(val_df)}")

    # Sınıf ağırlıklarını hesapla
    labels_array = train_df['label'].values
    weights = compute_class_weight('balanced', classes=np.array([0, 1, 2]), y=labels_array)
    print(f"Sinif agirliklari -- negative: {weights[0]:.3f} | neutral: {weights[1]:.3f} | positive: {weights[2]:.3f}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_weights = torch.tensor(weights, dtype=torch.float32).to(device)

    print("Tokenizer yükleniyor...")
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")

    train_dataset = SentimentDataset(train_df, tokenizer)
    val_dataset = SentimentDataset(val_df, tokenizer)

    print("Model yükleniyor...")
    model = RobertaForSequenceClassification.from_pretrained(
        "roberta-base",
        num_labels=3,
        id2label={0: "negative", 1: "neutral", 2: "positive"},
        label2id={"negative": 0, "neutral": 1, "positive": 2},
    )

    training_args = TrainingArguments(
        output_dir="models/roberta_sentiment",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir="models/logs",
        logging_steps=100,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        fp16=torch.cuda.is_available(),
        metric_for_best_model="eval_loss",
    )

    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )

    print("Eğitim başlıyor...")
    trainer.train()

    print("Model kaydediliyor...")
    model.save_pretrained("models/roberta_sentiment/final")
    tokenizer.save_pretrained("models/roberta_sentiment/final")
    print("Model kaydedildi: models/roberta_sentiment/final")

if __name__ == "__main__":
    train()
