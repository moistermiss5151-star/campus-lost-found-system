import argparse
import csv
import re
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict
import math

DATA_DIR = Path(__file__).parent / "data"
ITEMS_FILE = DATA_DIR / "items.csv"
TRAIN_FILE = DATA_DIR / "category_training.csv"

# Lightweight NLP: normalize text and map common alternate descriptions to shared terms.
SYNONYMS = {
    "cellphone": "phone", "mobile": "phone", "smartphone": "phone",
    "purse": "wallet", "billfold": "wallet",
    "rucksack": "bag", "backpack": "bag", "knapsack": "bag",
    "spectacles": "glasses", "eyeglasses": "glasses",
    "earbuds": "earphones", "headphones": "earphones",
    "sneakers": "shoes", "trainers": "shoes",
    " tumbler": "bottle", "flask": "bottle", "waterjug": "bottle",
    "id": "idcard", "identification": "idcard", "identificationcard": "idcard",
    "keys": "key", "keychain": "keyring",
    "notebook": "notebook", "journal": "notebook",
}
COLORS = {"black", "white", "red", "blue", "green", "yellow", "pink", "purple", "brown", "gray", "grey", "orange", "silver", "gold"}
LOCATIONS = ["library", "cafeteria", "gym", "classroom", "laboratory", "lab", "parking", "auditorium", "canteen", "hallway", "office", "court"]
STOPWORDS = {"the", "a", "an", "and", "or", "of", "for", "to", "in", "at", "with", "my", "is", "was", "it", "that", "this", "near", "on"}

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = [w.strip() for w in text.split() if w.strip() and w not in STOPWORDS]
    return [SYNONYMS.get(w, w) for w in words]

def extract_attributes(text):
    words = normalize(text)
    color = next((w for w in words if w in COLORS), "")
    location = next((loc for loc in LOCATIONS if loc in words), "")
    # Brand matching is deliberately conservative and based on the sample catalog vocabulary.
    brands = {"apple", "samsung", "xiaomi", "dell", "hp", "lenovo", "nike", "adidas", "puma", "casio", "anker", "jbl", "beyond"}
    brand = next((w for w in words if w in brands), "")
    return {"color": color, "location": location, "brand": brand}

class NaiveBayesClassifier:
    """Multinomial Naive Bayes implemented directly with token counts and Laplace smoothing."""
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_counts = Counter()
        self.word_counts = defaultdict(Counter)
        self.total_words = Counter()
        self.vocab = set()

    def fit(self, rows):
        for row in rows:
            label = row["category"].strip().lower()
            tokens = normalize(row["description"])
            self.class_counts[label] += 1
            self.word_counts[label].update(tokens)
            self.total_words[label] += len(tokens)
            self.vocab.update(tokens)
        return self

    def predict(self, text):
        tokens = normalize(text)
        if not self.class_counts:
            return "unknown", {}
        total_docs = sum(self.class_counts.values())
        scores = {}
        vocab_size = max(1, len(self.vocab))
        for label in self.class_counts:
            score = math.log(self.class_counts[label] / total_docs)
            denominator = self.total_words[label] + self.alpha * vocab_size
            for token in tokens:
                numerator = self.word_counts[label][token] + self.alpha
                score += math.log(numerator / denominator)
            scores[label] = score
        predicted = max(scores, key=scores.get)
        return predicted, scores

def load_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def get_classifier():
    return NaiveBayesClassifier().fit(load_csv(TRAIN_FILE))

def token_similarity(a, b):
    A, B = set(normalize(a)), set(normalize(b))
    if not A and not B:
        return 0.0
    return len(A & B) / len(A | B)

def date_similarity(a, b):
    if not a or not b:
        return 0.0
    try:
        da, db = datetime.strptime(a, "%Y-%m-%d"), datetime.strptime(b, "%Y-%m-%d")
        gap = abs((da-db).days)
        return max(0.0, 1 - gap / 15)
    except ValueError:
        return 0.0

def score_match(query, item, predicted_category):
    qattrs = extract_attributes(query)
    iattrs = extract_attributes(item["description"] + " " + item["brand"] + " " + item["color"] + " " + item["location"])
    category = 1.0 if predicted_category == item["category"].lower() else 0.0
    text = token_similarity(query, item["description"])
    color = 1.0 if qattrs["color"] and qattrs["color"] == item["color"].lower() else 0.0
    brand = 1.0 if qattrs["brand"] and qattrs["brand"] == item["brand"].lower() else 0.0
    location = 1.0 if qattrs["location"] and qattrs["location"] == item["location"].lower() else 0.0
    date = date_similarity(query_date(query), item["date"])
    # Weighted score: category and description drive relevance; attributes add useful evidence.
    score = 0.30*category + 0.25*text + 0.15*color + 0.15*brand + 0.10*location + 0.05*date
    evidence = []
    if category: evidence.append("same predicted category")
    if text > 0: evidence.append(f"shared description terms ({text:.2f})")
    if color: evidence.append("same color")
    if brand: evidence.append("same brand")
    if location: evidence.append("same location")
    if date > 0: evidence.append("close report date")
    return score, evidence

def query_date(text):
    m = re.search(r"\b(20\d\d-\d\d-\d\d)\b", text)
    return m.group(1) if m else ""

def keyword_baseline(query, items):
    q = set(normalize(query))
    ranked = []
    for item in items:
        words = set(normalize(item["description"] + " " + item["category"]))
        score = len(q & words) / max(1, len(q))
        ranked.append((score, item))
    return sorted(ranked, key=lambda x: x[0], reverse=True)

def intelligent_search(query, items, classifier, top_k=5):
    category, _ = classifier.predict(query)
    ranked = []
    for item in items:
        score, evidence = score_match(query, item, category)
        ranked.append((score, item, evidence))
    ranked.sort(key=lambda x: x[0], reverse=True)
    return category, ranked[:top_k]

def show_results(query, items, classifier):
    category, ranked = intelligent_search(query, items, classifier)
    print(f"\nInput: {query}")
    print(f"Naive Bayes predicted category: {category}")
    print("Top suggested found reports:")
    for rank, (score, item, evidence) in enumerate(ranked, 1):
        print(f"{rank}. [{score:.3f}] {item['id']} | {item['description']} | {item['location']} | {item['date']}")
        print("   Evidence: " + (", ".join(evidence) if evidence else "no strong matching evidence"))
    print("\nThese are suggestions only. The user must verify ownership.")

def main():
    parser = argparse.ArgumentParser(description="Intelligent Campus Lost-and-Found Matching System")
    parser.add_argument("--query", help="Describe the item you lost")
    parser.add_argument("--top", type=int, default=5, help="Number of matches to display")
    args = parser.parse_args()
    items = load_csv(ITEMS_FILE)
    classifier = get_classifier()
    query = args.query or input("Describe the item you lost: ")
    show_results(query, items, classifier)

if __name__ == "__main__":
    main()
