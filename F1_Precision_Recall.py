import numpy as np


def Threshold_values(f_crossv, Y_cv):
    threshold_vs = np.linspace(0.05, 0.95, 181)

    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics = (0, 0, 0, 0, 0.0, 0.0, 0.0)

    for value in threshold_vs:
        predictions = (f_crossv >= value).astype(int)

        true_p = int(np.sum((predictions == 1) & (Y_cv == 1)))
        true_n = int(np.sum((predictions == 0) & (Y_cv == 0)))
        false_p = int(np.sum((predictions == 1) & (Y_cv == 0)))
        false_n = int(np.sum((predictions == 0) & (Y_cv == 1)))

        accuracy = (true_p + true_n) / len(Y_cv) * 100
        precision = true_p / (true_p + false_p + 1e-15) * 100
        recall = true_p / (true_p + false_n + 1e-15) * 100
        f1_score = 2 * (precision * recall) / (precision + recall + 1e-15)

        if f1_score > best_f1:
            best_f1 = f1_score
            best_threshold = float(value)
            best_metrics = (
                true_p,
                true_n,
                false_p,
                false_n,
                accuracy,
                precision,
                recall,
            )

    tp, tn, fp, fn, acc, prec, rec = best_metrics

    print(f"\n=== WISCONSIN DATA SET (BEST THRESHOLD: {best_threshold:.4f}) ===")
    print("                     Predicted: 1 (M)   Predicted: 0 (B)")
    print("                   +------------------+------------------+")
    print(f"Actual: 1 (M)      |   TP: {tp:<10} |   FN: {fn:<10} |")
    print("                   +------------------+------------------+")
    print(f"Actual: 0 (B)      |   FP: {fp:<10} |   TN: {tn:<10} |")
    print("                   +------------------+------------------+")
    print(
        f"Accuracy: {acc:.2f}% | Precision: {prec:.2f}% | "
        f"Recall: {rec:.2f}% | F1-Score: {best_f1:.2f}%"
    )

    return round(best_threshold, 4), round(prec, 2), round(rec, 2), round(best_f1, 2)
