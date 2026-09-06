"""
multi_label.py
Multi-label classification — each JD has MULTIPLE correct tags simultaneously.
"""
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, hamming_loss


def prepare_multilabel_targets(tag_lists: list):
    mlb = MultiLabelBinarizer()
    y = mlb.fit_transform(tag_lists)
    return y, mlb


def train_multilabel_classifier(X, y):
    classifier = OneVsRestClassifier(LogisticRegression(max_iter=1000))
    classifier.fit(X, y)
    return classifier


"""def evaluate_multilabel(classifier, X, y, label_names):
    predictions = classifier.predict(X)
    h_loss = hamming_loss(y, predictions)
    f1_micro = f1_score(y, predictions, average="micro")
    f1_macro = f1_score(y, predictions, average="macro")
    print(f"Hamming loss: {h_loss:.4f}  (fraction of wrong individual label predictions)")
    print(f"F1 micro:     {f1_micro:.4f}  (dominated by common labels)")
    print(f"F1 macro:     {f1_macro:.4f}  (rare labels weighted equally to common ones)")
    return predictions """

def evaluate_multilabel(classifier, X, y, label_names, threshold=0.5):
    probabilities = classifier.predict_proba(X)
    predictions = (probabilities >= threshold).astype(int)

    h_loss = hamming_loss(y, predictions)
    f1_micro = f1_score(y, predictions, average="micro")
    f1_macro = f1_score(y, predictions, average="macro")

    print(f"Threshold:    {threshold:.2f}")
    print(f"Hamming loss: {h_loss:.4f}  (fraction of wrong individual label predictions)")
    print(f"F1 micro:     {f1_micro:.4f}  (dominated by common labels)")
    print(f"F1 macro:     {f1_macro:.4f}  (rare labels weighted equally to common ones)")

    return predictions    