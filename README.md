# Reliable Multilingual Question Answering

A multilingual QA system should identify when a supplied passage cannot support an answer. We compared span extraction and answerability prediction for Arabic, Korean and Telugu questions paired with English passages.

## Results and evaluation

The course-filtered TyDi/XOR data contained **6,335 training** and **1,155 validation** examples. On validation, integrated QA achieved **0.576 EM / 0.667 token F1**, compared with **0.236 / 0.300** for the BIO span labeller. For answerability, the BiLSTM averaged **0.757 ± 0.026 macro-F1** across three seeds. In a separate validation-tuned comparison, BiLSTM scored **0.787**, and integrated QA **0.839**. These figures represent different settings and are not independent test results.

We worked with lexical and BIO baselines, a recurrent answerability classifier and joint question–context encoding. Language-specific abstention calibration did not improve overall cross-fitted macro-F1. A separate frozen challenge comprised 30 examples. Performance varied by language, and the small perturbation set limits generalisation.

I implemented Korean unigram and bigram baselines, recurrent answerability modelling, integrated QA and abstention calibration, and coordinated report integration. Results reflect the shared course project. The historical corpus, submissions, trained weights and notebooks are excluded.

## Model architecture and evaluation pipeline

[answerability.py](answerability.py) preserves the original two-stream model. A frozen multilingual DistilBERT encoder embeds question and passage independently (48 and 192 tokens). Packed, bidirectional LSTMs with 128 hidden units per direction encode each stream. The classifier concatenates the question vector, passage vector, absolute difference and elementwise product, then projects through a 128-unit ReLU/dropout head to two logits. The original loop used weighted cross-entropy, Adam at 0.001, batches of 16 and three epochs.

[The integrated QA notebook](notebooks/integrated_qa.ipynb) contains the original window-aware span alignment, feature indexing, masked context offsets and answer decoding. It fine-tunes multilingual BERT on joint question/passage windows (384 tokens, 128 stride, two epochs, batch size eight). The search compares the strongest CLS null score against the best valid span across features. Start and end predictions must be within the same passage window and at most 30 tokens apart. Unanswerable examples and incomplete training spans use CLS as the target.

```mermaid
flowchart TD
    A[Arabic Korean Telugu questions and English evidence] --> B[Frozen multilingual DistilBERT and two BiLSTMs]
    A --> C[Joint multilingual BERT QA windows]
    B --> D[Answerability logits]
    C --> E[Extracted span and null margin]
    E --> F[Global and per-language abstention thresholds]
    D --> G[Validation and frozen paired challenge]
    F --> G
```

[calibration.py](calibration.py) exports the original threshold search and five-fold cross-fitting routine. Each outer fold estimates a global and a language-specific threshold on the remaining data, stratifying by language and gold answerability. The frozen challenge checks whether minimal changes to the question or its evidence should change answerability. Challenge labels do not tune thresholds.

![Validation span results by model](validation-span.svg)

BiLSTM validation macro-F1 was strongest for Arabic (0.957) and weakest for Korean (0.510) in the reported comparison. Cross-fitted language thresholds did not improve overall macro-F1. Manual analysis flagged surface lexical matches, distractors, boundary errors and overconfident answers to unsupported questions. Validation-selected scores can be optimistic and the frozen challenge was small.

### Use the research code

Install `python3 -m pip install -r requirements.txt`. Run `python3 calibration.py scores.csv` with permitted saved scores using `lang,gold_answerable,no_answer_score`. Each language/label stratum should have at least five rows for five-fold stratification. The output shows out-of-fold macro-F1 and per-fold thresholds. No checkpoint is needed for this command.

For the integrated notebook, provide local JSONL files `local_data/train.jsonl` and `local_data/validation.jsonl`, using `lang,question,context,answerable,answer,answer_start`. `answer_start` is a zero-based character offset or −1 for unsupported examples. Use a compatible local fine-tuned QA checkpoint for inference. Optional training is disabled by default. Pulling model weights, when needed, is separate from the offline evaluation utilities. The original course slice, weights, validation rows, challenge items and output-bearing notebooks are not part of this release. The released code excerpts retain the model and evaluation logic; no historical neural training was rerun.

[The BiLSTM notebook](notebooks/bilstm_answerability.ipynb) contains the original data loaders, weighted loss, training loop and validation pass. Use the same local JSONL schema and enable the explicit execution switch to train on your permitted data. It reports overall and per-language error metrics.

## Run the evaluation example

Run `python3 evaluate.py` with Python 3.10+. It calculates exact match, token overlap F1, and binary macro-F1 for four fictional examples. Supply your own JSON file as the first argument with rows containing `gold` and `prediction` strings. An empty string represents no answer. This example uses simple whitespace tokenisation and demonstrates metric mechanics, not the historical multilingual scoring pipeline.
