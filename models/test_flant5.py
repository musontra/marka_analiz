from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch

def generate_report(brand, sentiment, topics, complaints, praises):
    print("Model yükleniyor...")
    tokenizer = T5Tokenizer.from_pretrained("models/flant5_report/final")
    model = T5ForConditionalGeneration.from_pretrained("models/flant5_report/final")
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    prompt = f"""Brand: {brand}
Sentiment: {sentiment}
Topics: {', '.join(topics)}
Complaints: {', '.join(complaints)}
Praises: {', '.join(praises)}"""

    print(f"\nGirdi:\n{prompt}\n")

    inputs = tokenizer(
        prompt, return_tensors="pt",
        max_length=512, truncation=True
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )

    report = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Üretilen Rapor:\n{report}")
    return report

if __name__ == "__main__":
    generate_report(
        brand="Nike",
        sentiment="62% Positive, 28% Negative, 10% Neutral",
        topics=["quality", "design", "price", "basketball", "campaign"],
        complaints=["sole detaches", "expensive", "customer service"],
        praises=["comfortable", "stylish", "innovative technology"]
    )