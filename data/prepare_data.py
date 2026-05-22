import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

def load_twitter_data():
    print("Twitter verisi yükleniyor...")
    df = pd.read_csv("data/Twitter_Data.csv")
    df = df.dropna(subset=['clean_text', 'category'])
    df = df[df['clean_text'].str.strip() != '']
    label_map = {-1.0: 0, 0.0: 1, 1.0: 2}
    df['label'] = df['category'].map(label_map)
    df = df[['clean_text', 'label']].rename(columns={'clean_text': 'text'})
    print(f"Twitter kayıt: {len(df)}")
    return df

def load_amazon_data():
    print("\nAmazon verisi yükleniyor...")
    dataset = load_dataset("fancyzhx/amazon_polarity", split="train")
    df = dataset.to_pandas()
    df = df[['content', 'label']].dropna()
    df = df.rename(columns={'content': 'text'})
    # Amazon: 0=negatif, 1=pozitif — birleşik şemaya remap et: 0→0, 1→2
    neg = df[df['label'] == 0].sample(100000, random_state=42)
    pos = df[df['label'] == 1].sample(100000, random_state=42)
    df = pd.concat([neg, pos]).reset_index(drop=True)
    df['label'] = df['label'].map({0: 0, 1: 2})
    print(f"Amazon kayıt: {len(df)}")
    print(f"Etiket dağılımı:\n{df['label'].value_counts().sort_index()}")
    return df

def merge_and_split():
    twitter_df = load_twitter_data()
    amazon_df = load_amazon_data()
    
    # Birleştir
    combined = pd.concat([twitter_df, amazon_df], ignore_index=True)
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"\nToplam birleşik kayıt: {len(combined)}")
    print(f"Etiket dağılımı:\n{combined['label'].value_counts().sort_index()}")
    print("  0 = Negatif, 1 = Nötr, 2 = Pozitif")
    
    # Train / Val / Test split
    train, temp = train_test_split(combined, test_size=0.2, random_state=42, stratify=combined['label'])
    val, test = train_test_split(temp, test_size=0.5, random_state=42, stratify=temp['label'])
    
    train.to_csv("data/train.csv", index=False)
    val.to_csv("data/val.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    
    print(f"\nTrain: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    print("Kaydedildi: data/train.csv, data/val.csv, data/test.csv")

if __name__ == "__main__":
    merge_and_split()