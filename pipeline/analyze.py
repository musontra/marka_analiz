import torch
import requests
import time
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from transformers import T5ForConditionalGeneration, T5Tokenizer
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
from collections import Counter

# ── 1. Trustpilot'tan veri çek ──
def fetch_comments(brand_name, limit=300):
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipeline.trustpilot_scraper import fetch_trustpilot_reviews
    return fetch_trustpilot_reviews(brand_name, limit=limit)
# ── 2. Sentiment analizi ──
def analyze_sentiment(comments, tokenizer, model, device):
    print("Sentiment analizi yapılıyor...")
    all_preds = []
    all_scores = []
    batch_size = 32
    
    for i in range(0, len(comments), batch_size):
        batch = comments[i:i+batch_size]
        encoding = tokenizer(
            batch, max_length=128, padding=True,
            truncation=True, return_tensors='pt'
        ).to(device)
        with torch.no_grad():
            outputs = model(**encoding)
        
        # Softmax ile güven skorları al
        import torch.nn.functional as F
        probs = F.softmax(outputs.logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        
        all_preds.extend(preds)
        all_scores.extend(probs)
    
    # Güven eşiği uygula — düşük güvenli tahminleri nötr say
    adjusted_preds = []
    threshold = 0.45  # %45 güven altındaysa nötr
    for pred, score in zip(all_preds, all_scores):
        if score[pred] < threshold:
            adjusted_preds.append(1)  # nötr
        else:
            adjusted_preds.append(pred)
    
    counts = Counter(adjusted_preds)
    total = len(adjusted_preds)
    result = {
        'negative': round(counts.get(0, 0) / total * 100),
        'neutral':  round(counts.get(1, 0) / total * 100),
        'positive': round(counts.get(2, 0) / total * 100),
    }
    print(f"  Pozitif: %{result['positive']} | Negatif: %{result['negative']} | Nötr: %{result['neutral']}")
    return result, adjusted_preds

# ── 3. Konu modelleme ──
def get_topics(comments):
    print("Konu modelleme yapılıyor...")
    from sklearn.feature_extraction.text import CountVectorizer

    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    
    vectorizer = CountVectorizer(
        stop_words="english",
        min_df=1,
        ngram_range=(1, 2)
    )
    
    topic_model = BERTopic(
        embedding_model=embedding_model,
        vectorizer_model=vectorizer,
        nr_topics=6,
        verbose=False
    )
    topics, _ = topic_model.fit_transform(comments)
    topic_info = topic_model.get_topic_info()

    topic_names = []
    for topic_id in topic_info['Topic'].tolist():
        if topic_id != -1:
            words = topic_model.get_topic(topic_id)
            if words:
                top_words = [w[0] for w in words[:3]]
                topic_names.append(', '.join(top_words))
    print(f"  Temalar: {topic_names}")
    return topic_names
# ── 4. Şikayet ve övgü çıkar ──
def extract_complaints_praises(comments, preds):
    def first_sentence(text):
        text = text.strip()
        for sep in ['. ', '! ', '? ', '\n']:
            idx = text.find(sep)
            if 20 < idx < 300:
                return text[:idx+1].strip()
        return text[:250].strip()

    neg_comments = [c for c, p in zip(comments, preds) if p == 0][:5]
    pos_comments = [c for c, p in zip(comments, preds) if p == 2][:5]
    complaints = [first_sentence(c) for c in neg_comments]
    praises = [first_sentence(c) for c in pos_comments]
    return complaints, praises

# ── 5. Rapor üret ──
def generate_report(brand, sentiment, topics, complaints, praises, t5_model, t5_tokenizer, device):
    print("Rapor üretiliyor...")
    
    complaint_text = '; '.join(complaints[:3]) if complaints else 'no major complaints'
    praise_text = '; '.join(praises[:3]) if praises else 'no major praises'
    topic_text = ' | '.join(topics[:5]) if topics else 'general brand discussion'
    
    dominant = max(sentiment, key=sentiment.get)
    dominant_label = {"positive": "positive", "negative": "negative", "neutral": "mixed"}[dominant]

    prompt = f"""Brand: {brand}
Overall sentiment: {dominant_label} ({sentiment['positive']}% positive, {sentiment['negative']}% negative, {sentiment['neutral']}% neutral)
Main topics: {topic_text}
Key complaints: {complaint_text}
Key praises: {praise_text}
Write a detailed executive summary covering the overall customer sentiment with percentages, the main complaints and problem areas, and the key strengths praised by customers:"""

    inputs = t5_tokenizer(
        prompt, return_tensors="pt",
        max_length=512, truncation=True
    ).to(device)

    with torch.no_grad():
        outputs = t5_model.generate(
            **inputs,
            max_new_tokens=400,
            min_new_tokens=60,
            num_beams=4,
            length_penalty=2.0,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
    return t5_tokenizer.decode(outputs[0], skip_special_tokens=True)

# ── Ana fonksiyon ──
def analyze_brand(brand_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}\n")

    # Modelleri yükle
    print("Modeller yükleniyor...")
    rob_tokenizer = RobertaTokenizer.from_pretrained("models/roberta_sentiment/final")
    rob_model = RobertaForSequenceClassification.from_pretrained("models/roberta_sentiment/final").to(device)
    rob_model.eval()

    t5_tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-large")
    t5_model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-large").to(device)
    t5_model.eval()
    print("Modeller yüklendi.\n")

    # Pipeline
    comments = fetch_comments(brand_name, limit=300)
    if len(comments) < 10:
        return "Yeterli veri çekilemedi."

    sentiment, preds = analyze_sentiment(comments, rob_tokenizer, rob_model, device)
    topics = get_topics(comments)
    complaints, praises = extract_complaints_praises(comments, preds)
    report = generate_report(brand_name, sentiment, topics, complaints, praises, t5_model, t5_tokenizer, device)

    print("\n" + "="*50)
    print(f"MARKA: {brand_name}")
    print("="*50)
    print(f"Sentiment: %{sentiment['positive']} Pozitif | %{sentiment['negative']} Negatif | %{sentiment['neutral']} Nötr")
    print(f"Temalar: {', '.join(topics[:5])}")
    print(f"\nYönetici Özeti:\n{report}")
    print("="*50)

    return {
        "brand": brand_name,
        "sentiment": sentiment,
        "topics": topics,
        "report": report
    }

if __name__ == "__main__":
    analyze_brand("Nike")