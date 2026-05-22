from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
import time

def find_trustpilot_url(brand_name, driver):
    """Trustpilot'ta arama yapıp doğru URL'yi bul"""
    search_url = f"https://www.trustpilot.com/search?query={brand_name.replace(' ', '+')}"
    print(f"  Arama yapılıyor: {search_url}")
    driver.get(search_url)
    time.sleep(3)
    
    try:
        first_result = driver.find_element(By.CSS_SELECTOR, "a[href*='/review/']")
        href = first_result.get_attribute('href')
        # Sadece base URL'yi al, query string olmadan
        base = href.split('?')[0]
        print(f"  Bulunan URL: {base}")
        return base
    except:
        brand_slug = brand_name.lower().replace(' ', '')
        fallback = f"https://www.trustpilot.com/review/{brand_slug}.com"
        print(f"  Arama sonucu bulunamadı, varsayılan URL deneniyor: {fallback}")
        return fallback

def fetch_trustpilot_reviews(brand_name, limit=100):
    print(f"Trustpilot'tan '{brand_name}' yorumları çekiliyor...")
    
    options = Options()
    options.add_argument("--headless")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option('useAutomationExtension', False)
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36")

    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()),
        options=options
    )
    driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")

    comments = []
    page = 1

    try:
        # Önce doğru URL'yi bul
        base_url = find_trustpilot_url(brand_name, driver)
        print(f"  Analiz URL: {base_url}")

        while len(comments) < limit:
            url = f"{base_url}?page={page}"
            print(f"  Sayfa {page}: {url}")
            driver.get(url)
            time.sleep(3)

            try:
                WebDriverWait(driver, 10).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, "[data-service-review-text-typography]"))
                )
                reviews = driver.find_elements(By.CSS_SELECTOR, "[data-service-review-text-typography]")
            except:
                reviews = driver.find_elements(By.CSS_SELECTOR, "p.typography_body-l__KUYFJ")

            if not reviews:
                print(f"  Sayfa {page}'de yorum bulunamadı, duruyoruz.")
                break

            for r in reviews:
                text = r.text.strip()
                if len(text) > 30:
                    comments.append(text)

            print(f"  Toplam: {len(comments)} yorum")
            page += 1
            time.sleep(2)

    except Exception as e:
        print(f"Hata: {e}")
    finally:
        driver.quit()

    comments = list(dict.fromkeys(comments))[:limit]
    print(f"Toplam {len(comments)} yorum çekildi.")
    return comments

if __name__ == "__main__":
    reviews = fetch_trustpilot_reviews("iPhone 17", limit=50)
    if reviews:
        print("\nÖrnek yorumlar:")
        for r in reviews[:5]:
            print(f"  - {r[:100]}")
    else:
        print("Yorum çekilemedi.")