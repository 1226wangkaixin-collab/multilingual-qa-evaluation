"""Small independent metric example. Default inputs are fictional."""
from collections import Counter
import json
from pathlib import Path
import sys

EXAMPLES = [
    {"gold": "the blue notebook", "prediction": "blue notebook"},
    {"gold": "the library", "prediction": "the library"},
    {"gold": "", "prediction": ""},
    {"gold": "", "prediction": "unknown location"},
]


def f1(shared, predicted, actual):
    return 2 * shared / (predicted + actual) if predicted + actual else 1.0


def evaluate(rows):
    exact = token = 0.0
    gold_labels, predicted_labels = [], []
    for row in rows:
        gold = row["gold"].casefold().split()
        pred = row["prediction"].casefold().split()
        exact += gold == pred
        overlap = sum((Counter(gold) & Counter(pred)).values())
        token += f1(overlap, len(pred), len(gold))
        gold_labels.append(bool(gold))
        predicted_labels.append(bool(pred))
    macro = sum(f1(sum(a == b == label for a, b in zip(gold_labels, predicted_labels)),
                   predicted_labels.count(label), gold_labels.count(label))
                for label in (True, False)) / 2
    return {"exact_match": exact / len(rows), "token_f1": token / len(rows), "macro_f1": macro}


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else EXAMPLES
    print(json.dumps(evaluate(rows), indent=2))
