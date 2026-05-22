import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import torch
from pipeline.analyze import (
    fetch_comments, analyze_sentiment, get_topics,
    extract_complaints_praises, generate_report
)
from transformers import (
    RobertaTokenizer, RobertaForSequenceClassification,
    T5ForConditionalGeneration, T5Tokenizer
)

st.set_page_config(
    page_title="Marka Algısı Analiz Sistemi",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rob_tokenizer = RobertaTokenizer.from_pretrained("models/roberta_sentiment/final")
    rob_model = RobertaForSequenceClassification.from_pretrained(
        "models/roberta_sentiment/final").to(device)
    rob_model.eval()
    t5_tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-large")
    t5_model = T5ForConditionalGeneration.from_pretrained(
        "google/flan-t5-large").to(device)
    t5_model.eval()
    return rob_tokenizer, rob_model, t5_tokenizer, t5_model, device

# ── Başlık ──
st.title("📊 Marka Algısı Analiz Sistemi")
st.markdown("Trustpilot üzerindeki gerçek müşteri yorumlarını analiz ederek yöneticiye sunulabilecek raporlar üretir.")
st.caption("⚠️ Veri kaynağı Trustpilot'tur. Trustpilot'a kullanıcılar genellikle şikayet amacıyla yorum yaptığından sentiment dağılımı eleştirel eğilimli çıkabilir.")
st.divider()

# ── Giriş ──
col_input, col_btn = st.columns([4, 1])
with col_input:
    brand_name = st.text_input(
        "🔍 Marka veya ürün adı girin:",
        placeholder="Örn: Nike, Apple, Tesla, Adidas, Samsung...",
        label_visibility="collapsed"
    )
with col_btn:
    analyze_btn = st.button("Analiz Et", type="primary", use_container_width=True)

if analyze_btn and brand_name:

    with st.spinner("Modeller yükleniyor..."):
        rob_tokenizer, rob_model, t5_tokenizer, t5_model, device = load_models()

    with st.spinner(f"'{brand_name}' için Trustpilot yorumları çekiliyor... (bu işlem ~1 dakika sürebilir)"):
        comments = fetch_comments(brand_name, limit=200)

    if len(comments) < 10:
        st.error(f"'{brand_name}' için Trustpilot'ta yeterli yorum bulunamadı. Farklı bir marka veya İngilizce marka adı deneyin.")
    else:
        st.success(f"✅ {len(comments)} gerçek müşteri yorumu çekildi ve analiz edildi.")

        with st.spinner("Sentiment analizi yapılıyor..."):
            sentiment, preds = analyze_sentiment(
                comments, rob_tokenizer, rob_model, device)

        with st.spinner("Konu modelleme yapılıyor..."):
            topics = get_topics(comments)

        complaints, praises = extract_complaints_praises(comments, preds)

        with st.spinner("Yönetici raporu üretiliyor..."):
            report = generate_report(
                brand_name, sentiment, topics,
                complaints, praises, t5_model, t5_tokenizer, device
            )

        # ── Sonuçlar ──
        st.divider()
        st.subheader(f"📈 {brand_name} — Analiz Sonuçları")

        # Sentiment
        col1, col2, col3 = st.columns(3)
        col1.metric("✅ Pozitif", f"%{sentiment['positive']}")
        col2.metric("❌ Negatif", f"%{sentiment['negative']}")
        col3.metric("➖ Nötr", f"%{sentiment['neutral']}")

        st.divider()

        # Temalar
        st.subheader("🗂️ Öne Çıkan Temalar")
        clean_topics = [t for t in topics if 'http' not in t and len(t) > 5][:5]
        if clean_topics:
            cols = st.columns(len(clean_topics))
            for i, topic in enumerate(clean_topics):
                cols[i].info(f"**Tema {i+1}**\n\n{topic}")
        else:
            st.info("Yeterli tema tespit edilemedi.")

        st.divider()

        # Şikayet ve övgüler
        col_neg, col_pos = st.columns(2)
        with col_neg:
            st.subheader("👎 Öne Çıkan Şikayetler")
            if complaints:
                for c in complaints[:3]:
                    st.error(c)
            else:
                st.info("Şikayet tespit edilemedi.")
        with col_pos:
            st.subheader("👍 Öne Çıkan Övgüler")
            if praises:
                for p in praises[:3]:
                    st.success(p)
            else:
                st.info("Bu marka için yeterli olumlu yorum tespit edilemedi.")

        st.divider()

        # Yönetici raporu
        st.subheader("📝 Yönetici Özeti")
        st.info(report)

        st.divider()
        st.caption("⚠️ Not: Bu analiz Trustpilot müşteri yorumları kullanılarak üretilmiştir. Trustpilot'a kullanıcılar genellikle şikayet amacıyla yorum yaptığından sentiment dağılımı eleştirel eğilimli çıkabilir. Sonuçlar genel eğilimleri yansıtır.")

elif analyze_btn and not brand_name:
    st.warning("Lütfen bir marka adı girin.")