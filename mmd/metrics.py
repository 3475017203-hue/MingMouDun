import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def eer(labels, scores):
    """等错误率（labels: 1=伪造）。返回 (eer, threshold)。"""
    fpr, tpr, thr = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def summarize(labels, scores, thr=0.5):
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    pred = (scores >= thr).astype(int)
    e, et = eer(labels, scores)
    return {
        "AUC": float(roc_auc_score(labels, scores)),
        "ACC": float((pred == labels).mean()),
        "EER": e,
        "EER_thr": et,
        "N": int(len(labels)),
    }
