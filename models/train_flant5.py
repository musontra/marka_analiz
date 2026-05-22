import pandas as pd
import json
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments
from torch.utils.data import Dataset
import torch

# ── Eğitim verisi oluştur ──
training_data = [
    {
        "input": "Brand: Nike\nSentiment: 65% Positive, 25% Negative, 10% Neutral\nTopics: quality, design, price, customer_service\nComplaints: sole detaches, expensive\nPraises: comfortable, stylish",
        "output": "Nike's overall reception is largely positive, with customers praising comfort and design. However, durability concerns persist, with multiple users reporting sole detachment issues. Pricing remains a recurring criticism, with many questioning the value proposition compared to competitors."
    },
    {
        "input": "Brand: Adidas\nSentiment: 70% Positive, 20% Negative, 10% Neutral\nTopics: design, comfort, price, delivery\nComplaints: sizing runs small, slow delivery\nPraises: great design, durable material",
        "output": "Adidas enjoys strong positive sentiment, particularly around design and durability. Customers frequently highlight the quality of materials as a key strength. Sizing inconsistency and delivery speed are the primary pain points, with several customers recommending ordering a size up."
    },
    {
        "input": "Brand: Apple\nSentiment: 72% Positive, 18% Negative, 10% Neutral\nTopics: performance, price, design, battery\nComplaints: too expensive, battery life\nPraises: premium design, fast performance",
        "output": "Apple maintains strong brand loyalty with customers consistently praising performance and design quality. The premium pricing is the most common criticism, with battery life also emerging as a notable concern. Despite cost concerns, the majority of customers express satisfaction with their purchase."
    },
    {
        "input": "Brand: Samsung\nSentiment: 60% Positive, 30% Negative, 10% Neutral\nTopics: display, camera, price, software\nComplaints: software issues, overheating\nPraises: excellent display, great camera",
        "output": "Samsung receives mixed but generally positive feedback, with the display and camera quality standing out as major strengths. Software stability and occasional overheating issues are recurring complaints. The competitive pricing is seen as an advantage over premium competitors."
    },
    {
        "input": "Brand: Tesla\nSentiment: 55% Positive, 35% Negative, 10% Neutral\nTopics: technology, price, service, range\nComplaints: poor customer service, high price\nPraises: innovative technology, driving experience",
        "output": "Tesla generates polarized opinions, with strong praise for its innovative technology and driving experience. Customer service quality emerges as the most significant pain point, with many reporting long wait times for repairs. The high price point is frequently mentioned, though most owners consider the technology worth the premium."
    },
    {
        "input": "Brand: Zara\nSentiment: 58% Positive, 32% Negative, 10% Neutral\nTopics: fashion, price, quality, sizing\nComplaints: quality declining, inconsistent sizing\nPraises: trendy designs, affordable fashion",
        "output": "Zara is praised for its trend-forward designs at accessible price points. However, quality concerns have grown, with customers noting a decline in material quality over recent seasons. Sizing inconsistency across different product lines remains a persistent issue that affects customer satisfaction."
    },
    {
        "input": "Brand: Sony\nSentiment: 75% Positive, 15% Negative, 10% Neutral\nTopics: audio_quality, build, price, warranty\nComplaints: expensive, warranty issues\nPraises: excellent sound, premium build quality",
        "output": "Sony enjoys high customer satisfaction, particularly for audio quality and build standards. The brand is consistently associated with premium craftsmanship. Pricing is the main barrier for potential customers, while warranty claim processes draw some negative feedback from existing owners."
    },
    {
        "input": "Brand: H&M\nSentiment: 50% Positive, 40% Negative, 10% Neutral\nTopics: price, quality, fashion, sustainability\nComplaints: poor quality, not sustainable\nPraises: affordable, trendy styles",
        "output": "H&M faces significant criticism around product quality and sustainability practices, with many customers noting that garments do not last long despite the affordable pricing. The brand's trendy offerings at low price points attract customers, but sustainability concerns are increasingly influencing purchasing decisions."
    },
]

class ReportDataset(Dataset):
    def __init__(self, data, tokenizer, max_input=512, max_target=200):
        self.data = data
        self.tokenizer = tokenizer
        self.max_input = max_input
        self.max_target = max_target

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        input_enc = self.tokenizer(
            item['input'], max_length=self.max_input,
            padding='max_length', truncation=True, return_tensors='pt'
        )
        target_enc = self.tokenizer(
            item['output'], max_length=self.max_target,
            padding='max_length', truncation=True, return_tensors='pt'
        )
        labels = target_enc['input_ids'].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': input_enc['input_ids'].squeeze(),
            'attention_mask': input_enc['attention_mask'].squeeze(),
            'labels': labels
        }

def train():
    print("FLAN-T5 tokenizer yükleniyor...")
    tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")

    print("FLAN-T5 model yükleniyor...")
    model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-base")

    dataset = ReportDataset(training_data, tokenizer)
    print(f"Eğitim verisi: {len(dataset)} örnek")

    training_args = TrainingArguments(
        output_dir="models/flant5_report",
        num_train_epochs=50,
        per_device_train_batch_size=2,
        learning_rate=5e-4,
        logging_steps=10,
        save_steps=100,
        warmup_steps=20,
        weight_decay=0.01,
        fp16=False,  # fp16 kapalı
        bf16=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )

    print("Eğitim başlıyor...")
    trainer.train()

    print("Model kaydediliyor...")
    model.save_pretrained("models/flant5_report/final")
    tokenizer.save_pretrained("models/flant5_report/final")
    print("Model kaydedildi: models/flant5_report/final")

if __name__ == "__main__":
    train()