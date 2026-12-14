# Reliable Multilingual Question Answering

A multilingual QA system should identify when a supplied passage cannot support an answer. We compared span extraction and answerability prediction for Arabic, Korean and Telugu questions paired with English passages.

## Results and evaluation

The course-filtered TyDi/XOR data contained **6,335 training** and **1,155 validation** examples. On validation, integrated QA achieved **0.576 EM / 0.667 token F1**, compared with **0.236 / 0.300** for the BIO span labeller. For answerability, the BiLSTM averaged **0.757 ± 0.026 macro-F1** across three seeds. In a separate validation-tuned comparison, BiLSTM scored **0.787**, and integrated QA **0.839**. These figures represent different settings and are not independent test results.

We worked with lexical and BIO baselines, a recurrent answerability classifier and joint question–context encoding. Language-specific abstention calibration did not improve overall cross-fitted macro-F1. A separate frozen challenge comprised 30 examples. Performance varied by language, and the small perturbation set limits generalisation.

I implemented Korean unigram and bigram baselines, recurrent answerability modelling, integrated QA and abstention calibration, and coordinated report integration. Results reflect the shared course project. The historical corpus, submissions, trained weights and notebooks are excluded.

## Run the evaluation example

Run `python3 evaluate.py` with Python 3.10+. It calculates exact match, token overlap F1, and binary macro-F1 for four fictional examples. Supply your own JSON file as the first argument with rows containing `gold` and `prediction` strings. An empty string represents no answer. This example uses simple whitespace tokenisation and demonstrates metric mechanics, not the historical multilingual scoring pipeline.
