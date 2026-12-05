# 6-Minute Demo Outline (adjust to actual implementation)

**0:00–0:40 — Problem**
Explain how owners and finders may describe the same item differently.

**0:40–1:20 — Architecture**
Show the NLP -> Naive Bayes -> matching/ranking pipeline and the keyword baseline.

**1:20–3:20 — Derived cases**
Run at least three live queries using descriptions not copied verbatim from catalog rows. Show predicted category, ranked results, scores, and evidence. Explain why synonyms and attribute matches matter.

**3:20–4:20 — Baseline comparison**
Run `python evaluate.py` and discuss the measured results. Do not cherry-pick or claim the intelligent system wins unless the results support that conclusion.

**4:20–5:20 — Edge/failure case**
Try an ambiguous or unrelated query. Explain why a top-ranked result is only a relative suggestion and may still be wrong.

**5:20–6:00 — Limits and close**
Mention synthetic data, small vocabulary, score limitations, privacy, and human verification.

**Questions (3 minutes):** Be ready to explain Naive Bayes, Laplace smoothing, token normalization, score weights, baseline, test split/data limitations, false matches, and future improvements.
