import requests
import pandas as pd
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
import time

def fetch_reddit_comments(brand_name, limit=500):
    print(f"Reddit'ten '{brand_name}' yorumları çekiliyor...")
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    }
    comments = []
    
    # Farklı subredditlerden çek
    subreddits = ['all', 'reviews', 'Sneakers', 'BuyItForLife', 'femalefashionadvice']
    
    for subreddit in subreddits:
        if len(comments) >= limit:
            break
        try:
            url = f"https://www.reddit.com/r/{subreddit}/search.json?q={brand_name}&sort=relevance&limit=100&restrict_sr=false"
            response = requests.get(url, headers=headers, timeout=15)
            print(f"  r/{subreddit} → Status: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                posts = data['data']['children']
                for post in posts:
                    text = post['data'].get('selftext', '')
                    title = post['data'].get('title', '')
                    if len(text) > 30:
                        comments.append(text)
                    if len(title) > 20:
                        comments.append(title)
                print(f"  Toplam şu ana kadar: {len(comments)}")
            
            time.sleep(2)
        except Exception as e:
            print(f"  Hata: {e}")
    
    print(f"Toplam {len(comments)} yorum çekildi.")
    return comments

def run_bertopic(comments, brand_name):
    print("BERTopic çalıştırılıyor...")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    topic_model = BERTopic(
        embedding_model=embedding_model,
        nr_topics=8,
        verbose=True
    )
    topics, probs = topic_model.fit_transform(comments)
    topic_info = topic_model.get_topic_info()
    
    print("\n── Tespit Edilen Temalar ──")
    print(topic_info[['Topic', 'Count', 'Name']].to_string())
    
    print("\n── Tema Detayları ──")
    for topic_id in topic_info['Topic'].tolist():
        if topic_id != -1:
            words = topic_model.get_topic(topic_id)
            if words:
                word_list = [w[0] for w in words[:5]]
                print(f"Tema {topic_id}: {', '.join(word_list)}")
    
    return topic_model, topics, topic_info

if __name__ == "__main__":
    brand = "Nike"
    comments = fetch_reddit_comments(brand, limit=500)
    if len(comments) > 10:
        topic_model, topics, topic_info = run_bertopic(comments, brand)
        topic_model.save("models/bertopic_model", serialization="pickle")
        print("BERTopic modeli kaydedildi: models/bertopic_model")
        topic_info.to_csv("data/topic_results.csv", index=False)
        print("Tema sonuçları kaydedildi: data/topic_results.csv")
    else:
        print("Yeterli yorum çekilemedi.")