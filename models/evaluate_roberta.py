import pandas as pd
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
import numpy as np

def evaluate():
    print("Model yükleniyor...")
    tokenizer = RobertaTokenizer.from_pretrained("models/roberta_sentiment/final")
    model = RobertaForSequenceClassification.from_pretrained("models/roberta_sentiment/final")
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Cihaz: {device}")

    print("Test verisi yükleniyor...")
    test_df = pd.read_csv("data/test.csv").dropna(subset=['text', 'label'])
    test_df['text'] = test_df['text'].astype(str)

    print(f"Test kayıt sayısı: {len(test_df)}")

    all_preds = []
    all_labels = test_df['label'].tolist()

    batch_size = 32
    for i in range(0, len(test_df), batch_size):
        if i % 1000 == 0:
            print(f"  İşleniyor: {i}/{len(test_df)}")
        batch = test_df['text'].iloc[i:i+batch_size].tolist()
        encoding = tokenizer(
            batch,
            max_length=128,
            padding=True,
            truncation=True,
            return_tensors='pt'
        ).to(device)
        with torch.no_grad():
            outputs = model(**encoding)
        preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
        all_preds.extend(preds)

    print("\n── Değerlendirme Sonuçları ──")
    print(f"Accuracy: {accuracy_score(all_labels, all_preds):.4f}")
    print(f"F1-Score (Macro): {f1_score(all_labels, all_preds, average='macro'):.4f}")
    print("\nDetaylı Rapor:")
    print(classification_report(all_labels, all_preds, 
                                target_names=['Negatif', 'Nötr', 'Pozitif']))
    print("\nConfusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))

if __name__ == "__main__":
    evaluate()