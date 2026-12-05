import csv
from pathlib import Path
from app import load_csv, get_classifier, intelligent_search, keyword_baseline

ROOT = Path(__file__).parent
cases = load_csv(ROOT / "tests" / "evaluation_cases.csv")
items = load_csv(ROOT / "data" / "items.csv")
classifier = get_classifier()

category_correct = 0
match_correct = 0
baseline_correct = 0
normal_edge = 0
failure_cases = 0
rows = []

for case in cases:
    query = case["query"]
    expected_cat = case["expected_category"]
    expected_match = case["expected_top_match"]
    predicted_cat, ranked = intelligent_search(query, items, classifier, top_k=len(items))
    predicted_match = ranked[0][1]["id"] if ranked else ""
    baseline = keyword_baseline(query, items)
    baseline_match = baseline[0][1]["id"] if baseline else ""
    is_cat_correct = predicted_cat == expected_cat
    is_match_correct = predicted_match == expected_match
    is_base_correct = baseline_match == expected_match
    category_correct += int(is_cat_correct)
    match_correct += int(is_match_correct)
    baseline_correct += int(is_base_correct)
    if case["case_type"] in ("normal", "edge"):
        normal_edge += 1
    else:
        failure_cases += 1
    rows.append((case["case_id"], predicted_cat, expected_cat, predicted_match, expected_match,
                 baseline_match, is_cat_correct, is_match_correct, is_base_correct, case["case_type"]))

print(f"Total cases: {len(cases)}")
print(f"Category accuracy: {category_correct}/{len(cases)} = {category_correct/len(cases):.3f}")
print(f"Intelligent top-1 matching accuracy: {match_correct}/{len(cases)} = {match_correct/len(cases):.3f}")
print(f"Keyword baseline top-1 accuracy: {baseline_correct}/{len(cases)} = {baseline_correct/len(cases):.3f}")
print(f"Normal/edge cases: {normal_edge}; failure cases: {failure_cases}")
print("\nCase-level results:")
print("ID | Pred category | Expected category | System top-1 | Expected | Baseline top-1 | Cat OK | System OK | Baseline OK | Type")
for r in rows:
    print(" | ".join(map(str, r)))
