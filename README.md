# Intelligent Campus Lost-and-Found Matching System

A small Python prototype based on the approved proposal. It combines:
1. **Natural Language Processing (NLP):** text normalization, stop-word removal, synonym normalization, and simple attribute extraction.
2. **Pattern Recognition:** a hand-coded Multinomial Naive Bayes category classifier.
3. **Matching/search:** weighted scoring and ranking of found reports, with match evidence shown to the user.
4. **Baseline:** a simpler keyword-overlap ranking for comparison.

## Requirements
- Python 3.9 or newer
- No third-party packages required

## Run
From this folder:

```bash
python app.py
```

Or pass a query:

```bash
python app.py --query "I lost my black Samsung cellphone in the cafeteria"
```

## Data
- `data/category_training.csv`: small labeled examples used to train the Naive Bayes classifier.
- `data/items.csv`: sample found-item reports.
- `tests/evaluation_cases.csv`: 22 proposed evaluation queries with expected categories and top matches.

## Reproduce an evaluation
Run:

```bash
python evaluate.py
```

The script reports category accuracy, top-1 matching accuracy, and baseline top-1 accuracy. Treat the results as the current prototype's measured results, not as a claim about a real campus deployment.

## Design overview
Input description -> NLP normalization / synonym mapping -> Naive Bayes category prediction -> weighted matching against found reports -> ranked suggestions with evidence.

The matching score uses category (30%), text similarity (25%), color (15%), brand (15%), location (10%), and date proximity (5%). These weights are initial design choices and should be tested and discussed in the report.

## Limitations
- The dataset is synthetic and small; it does not represent real university reports.
- Attribute extraction uses a small hand-built vocabulary.
- Naive Bayes may misclassify very short, ambiguous, or out-of-vocabulary descriptions.
- Similarity scores are heuristic relevance scores, not calibrated probabilities.
- It does not verify ownership or expose sensitive contact details.
- The prototype does not yet provide a web interface or real user account system.

## Suggested next improvements
Add a simple GUI, collect consented anonymized campus data, expand synonym and attribute vocabularies, tune weights on a separate validation set, and add privacy-aware claim verification.

## Project integrity note
Record the actual implementation changes, tests, and AI assistance used. Do not claim results that have not been run or data that was not collected.
