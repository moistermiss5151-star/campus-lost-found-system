# Project Build Plan and Architecture

## Formal task
Given a user-written description of a lost item and a catalog of found reports, predict the item's category and rank found reports by likely relevance. The system returns suggestions and evidence, not a confirmed owner.

## AI justification
A plain exact-word lookup is brittle because people may use different terms for the same object (e.g., cellphone/mobile/phone, purse/wallet, rucksack/backpack). The system combines learned category prediction with normalized language features and ranked matching. The keyword baseline provides a simpler reference point.

## Syllabus areas
- Natural Language Processing: text normalization, stop-word filtering, synonym mapping, attribute extraction.
- Pattern Recognition: Naive Bayes classification of item category from text.
- Problem-solving/search: scoring and ranking candidate reports, then returning top-k suggestions.

## Integrated pipeline
1. User enters free-form item description.
2. NLP normalizes tokens and extracts simple attributes.
3. Naive Bayes predicts a category.
4. The predicted category and extracted details contribute to each report's weighted match score.
5. Candidate reports are sorted and presented with reasons.

## Core technique
Implement Multinomial Naive Bayes directly using class priors, token frequency counts, and Laplace smoothing. Do not substitute a library classifier for this component.

## Baseline
Keyword-overlap ranking: compare query tokens with each report's description/category and rank by overlap fraction.

## Evaluation
Use the supplied 22 cases: normal, edge, and failure/unrelated cases. Report category accuracy, system top-1 matching accuracy, baseline top-1 matching accuracy, and inspect errors individually. This is a small synthetic proof-of-concept evaluation, not a real-world deployment claim.

## Output
Ranked report IDs, descriptions, locations, dates, numeric heuristic scores, and matching evidence. A disclaimer reminds users to verify ownership.
