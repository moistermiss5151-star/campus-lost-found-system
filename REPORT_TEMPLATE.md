# An Intelligent Campus Lost-and-Found Matching System

**Author:** Johann Emmanuel L. del Fierro  
**Course / Section:** [fill in]  
**Date:** [fill in]

## 1. Problem and AI justification
Describe the campus lost-and-found problem, why varying descriptions make exact lookup insufficient, the formal input/output task, and why NLP + classification + ranking are useful. Name keyword overlap as the baseline.

## 2. System design
Explain the pipeline: user description -> NLP preprocessing and attribute extraction -> Naive Bayes category prediction -> weighted report ranking -> ranked suggestions with evidence. Explain the original Naive Bayes implementation, smoothing, score weights, and baseline.

## 3. Evaluation and baseline comparison
Insert the actual output from `python evaluate.py`. Include category accuracy, system top-1 matching accuracy, baseline top-1 accuracy, and a concise table or confusion matrix. Explain the dataset and its synthetic nature.

## 4. Failure analysis
Discuss actual incorrect cases after running the evaluation. Possible mechanisms to inspect include sparse descriptions, synonyms absent from the vocabulary, wrong predicted categories, unrelated reports still receiving nonzero scores, and imperfect attribute extraction. Use actual examples, not hypothetical claims presented as results.

## 5. Limits and societal considerations
Discuss small synthetic dataset, limited vocabularies, heuristic score calibration, campus-specific language, privacy of lost-item reports, risks of false matches, potential harm from revealing sensitive item details, and the need for human verification. Explain who benefits and who might be disadvantaged.

## References / data acknowledgments
List any external datasets, papers, tutorials, or code actually used. The initial sample data in this prototype is synthetic.
