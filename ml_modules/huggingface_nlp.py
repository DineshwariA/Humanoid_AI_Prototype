from transformers import pipeline

print("Loading Hugging Face model...")

sentiment_analyzer = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
)

print("\nHugging Face Sentiment Analysis Ready!")


def analyze_sentiment(text):

    result = sentiment_analyzer(text)[0]

    return {
        "text": text,
        "sentiment": result["label"],
        "confidence": round(result["score"], 4)
    }


# TESTING

tests = [
    "Hello! I am having a wonderful day.",
    "I am really disappointed with this result.",
    "The system is working perfectly.",
    "I am not happy with the performance."
]

for text in tests:

    print("\nInput:", text)
    print("Output:", analyze_sentiment(text))