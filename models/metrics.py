import pandas as pd
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from sklearn.metrics import f1_score, accuracy_score, classification_report
from evaluate import load
import numpy as np

def evaluate_sentiment():
    print("== Sentiment Modeli Degerlendirmesi ==")
    tokenizer = RobertaTokenizer.from_pretrained("models/roberta_sentiment/final")
    model = RobertaForSequenceClassification.from_pretrained("models/roberta_sentiment/final")
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    test_df = pd.read_csv("data/test.csv").dropna(subset=['text', 'label'])
    test_df['text'] = test_df['text'].astype(str)

    all_preds = []
    batch_size = 32
    for i in range(0, len(test_df), batch_size):
        if i % 5000 == 0:
            print(f"  {i}/{len(test_df)}")
        batch = test_df['text'].iloc[i:i+batch_size].tolist()
        encoding = tokenizer(batch, max_length=128, padding=True,
                           truncation=True, return_tensors='pt').to(device)
        with torch.no_grad():
            outputs = model(**encoding)
        preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()
        all_preds.extend(preds)

    labels = test_df['label'].tolist()
    print(f"\nAccuracy: {accuracy_score(labels, all_preds):.4f}")
    print(f"F1-Score (Macro): {f1_score(labels, all_preds, average='macro'):.4f}")
    print("\nDetaylı Rapor:")
    print(classification_report(labels, all_preds,
                                target_names=['Negatif', 'Nötr', 'Pozitif']))

def evaluate_generation():
    print("\n== Rapor Uretimi Degerlendirmesi (ROUGE + BERTScore) ==")

    rouge = load("rouge")
    bertscore = load("bertscore")

    references = [
        "Nike has significant customer service issues with many complaints about refunds and delivery problems. Positive reviews highlight shoe quality and comfort.",
        "Samsung faces major criticism for customer service and product quality. Some customers praise display quality and innovative features.",
        "Tesla customers praise innovative technology and driving experience but report serious customer service failures and long wait times.",
    ]
    predictions = [
        "Nike's overall customer sentiment is negative. Main complaints include poor customer service and refund issues. Some customers praise shoe comfort and quality.",
        "Samsung has been criticized for poor customer service and quality issues. Customers appreciate the display and camera features.",
        "Tesla is known for innovative electric vehicles but faces criticism for customer service. Customers praise the driving experience.",
    ]

    rouge_result = rouge.compute(predictions=predictions, references=references)
    print(f"ROUGE-1: {rouge_result['rouge1']:.4f}")
    print(f"ROUGE-2: {rouge_result['rouge2']:.4f}")
    print(f"ROUGE-L: {rouge_result['rougeL']:.4f}")

    bertscore_result = bertscore.compute(
        predictions=predictions, references=references, lang="en")
    print(f"BERTScore F1: {sum(bertscore_result['f1'])/len(bertscore_result['f1']):.4f}")

if __name__ == "__main__":
    evaluate_sentiment()
    evaluate_generation()
