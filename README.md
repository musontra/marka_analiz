# Marka Algısı Analiz ve Rapor Üreticisi
## YZM358 Doğal Dil İşleme — Proje

## Proje Hakkında
Trustpilot'taki gerçek müşteri yorumlarını analiz ederek yöneticiye sunulabilecek raporlar üreten uçtan uca NLP sistemi.

## Sistem Mimarisi
1. **Veri Toplama** — Trustpilot'tan Selenium ile gerçek müşteri yorumları
2. **Sentiment Analizi** — RoBERTa-base (fine-tuned)
3. **Konu Modelleme** — BERTopic
4. **Rapor Üretimi** — FLAN-T5-large

## Kurulum
```bash
pip install transformers datasets torch scikit-learn pandas numpy
pip install bertopic sentence-transformers streamlit selenium webdriver-manager
pip install evaluate rouge-score bert-score
```

## Çalıştırma
```bash
streamlit run app/streamlit_app.py
```

## Veri Setleri
| Veri Seti | Kayıt Sayısı | Kullanım |
|-----------|-------------|---------|
| Twitter Sentiments Dataset (Mendeley) | ~163,000 | RoBERTa eğitimi |
| Amazon Product Reviews (Hugging Face) | ~200,000 | RoBERTa eğitimi |
| Trustpilot (Selenium) | Dinamik | Gerçek zamanlı analiz |

## Değerlendirme Metrikleri

### Sentiment Modeli (RoBERTa — Test Seti: 36,297 örnek)
| Sınıf | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| Negatif | 0.94 | 0.95 | 0.95 | 13,551 |
| Nötr | 0.97 | 0.98 | 0.98 | 5,521 |
| Pozitif | 0.96 | 0.95 | 0.96 | 17,225 |
| **Macro Avg** | **0.96** | **0.96** | **0.96** | 36,297 |

- **Accuracy:** 0.9600
- **F1-Score (Macro):** 0.9600

### Rapor Üretimi (FLAN-T5-large)
| Metrik | Skor |
|--------|------|
| ROUGE-1 | 0.5034 |
| ROUGE-2 | 0.1139 |
| ROUGE-L | 0.3687 |
| BERTScore F1 | 0.9342 |
