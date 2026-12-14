"""Original threshold optimisation and five-fold cross-fitting, with local CSV input."""
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold


def choose_threshold(scores, gold_answerable):
    """Search all decision-changing threshold intervals; select the threshold maximizing binary macro-F1."""
    scores = np.asarray(scores, dtype=float)
    y = np.asarray(gold_answerable, dtype=int)
    order = np.argsort(scores, kind='mergesort')
    s, y = scores[order], y[order]
    uniq, starts, counts = np.unique(s, return_index=True, return_counts=True)
    positives = int(y.sum()); negatives = len(y)-positives
    tp, fp, fn, tn = 0, 0, positives, negatives

    def macro():
        f1_answerable = 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else 0.0
        f1_unanswerable = 2*tn/(2*tn+fn+fp) if (2*tn+fn+fp) else 0.0
        return (f1_answerable+f1_unanswerable)/2

    best_f1 = macro()
    best_t = float(np.nextafter(uniq[0], -np.inf))  # All examples are classified as unanswerable.
    for i, (start, count) in enumerate(zip(starts, counts)):
        vals = y[start:start+count]
        pos = int(vals.sum()); neg = int(count)-pos
        tp += pos; fn -= pos; fp += neg; tn -= neg
        this_f1 = macro()
        if i+1 < len(uniq):
            t = float((uniq[i]+uniq[i+1])/2)
        else:
            t = float(np.nextafter(uniq[-1], np.inf))
        if this_f1 > best_f1 + 1e-12:
            best_f1, best_t = this_f1, t
    return best_t, best_f1


def run_crossfit(data, seed=42, n_splits=5):
    data = data.reset_index(drop=True).copy()
    # Stratify jointly by language and answerability to represent minority classes in each fold.
    strata = data['lang'].astype(str) + '_' + data['gold_answerable'].astype(str)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pred_global = np.full(len(data), -1, dtype=int)
    pred_language = np.full(len(data), -1, dtype=int)
    fold_of = np.full(len(data), -1, dtype=int)
    threshold_records = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(data, strata), start=1):
        calib = data.iloc[train_idx]
        test = data.iloc[test_idx]
        g_t, _ = choose_threshold(calib.no_answer_score, calib.gold_answerable)
        pred_global[test_idx] = (test.no_answer_score.to_numpy() <= g_t).astype(int)
        fold_of[test_idx] = fold
        threshold_records.append({'seed':seed,'fold':fold,'method':'global','lang':'all','threshold':g_t})

        for lang in ['ar','ko','te']:
            calib_lang = calib[calib.lang == lang]
            test_lang_indices = test.index[test.lang == lang].to_numpy()
            l_t, _ = choose_threshold(calib_lang.no_answer_score, calib_lang.gold_answerable)
            pred_language[test_lang_indices] = (
                data.loc[test_lang_indices, 'no_answer_score'].to_numpy() <= l_t
            ).astype(int)
            threshold_records.append({'seed':seed,'fold':fold,'method':'language_specific','lang':lang,'threshold':l_t})

    assert (pred_global>=0).all() and (pred_language>=0).all() and (fold_of>=0).all()
    data['pred_global'] = pred_global
    data['pred_language'] = pred_language
    data['fold'] = fold_of
    return data, pd.DataFrame(threshold_records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", help="CSV: lang, gold_answerable (0/1), no_answer_score")
    args = parser.parse_args()
    data = pd.read_csv(args.scores)
    predictions, thresholds = run_crossfit(data)
    for method in ("pred_global", "pred_language"):
        print(method, f1_score(predictions.gold_answerable, predictions[method], average="macro"))
    print(thresholds.to_string(index=False))
