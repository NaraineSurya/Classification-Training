from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

import torch 
from sklearn.preprocessing import label_binarize
from sklearn.decomposition import PCA
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import pandas as pd


def evaluate(model, test_loader, output_dir, config=None, logger=None):

    device = next(model.parameters()).device
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    all_embeddings = []

    # Hook to extract penultimate features
    def hook_fn(module, input, output):
        all_embeddings.append(output.detach().cpu())

    # ======================================================
    # REGISTER ARCHITECTURE-SPECIFIC HOOK
    # ======================================================

    handle = None

    if hasattr(model, "fc"):  # ResNet
        handle = model.fc.register_forward_hook(hook_fn)

    elif hasattr(model, "head"):  # Swin Transformer
        handle = model.head.register_forward_hook(hook_fn)

    elif hasattr(model, "classifier"):  # Some models use classifier
        handle = model.classifier.register_forward_hook(hook_fn)

    else:
        raise ValueError("Unsupported model architecture for embedding extraction")

    # Register hook (ResNet specific: before FC)
    # handle = model.fc.register_forward_hook(hook_fn)

    with torch.no_grad():
        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            probs = F.softmax(outputs, dim=1)

            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    handle.remove()

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    all_embeddings = torch.cat(all_embeddings).numpy()

    os.makedirs(output_dir, exist_ok=True)

    # ======================================================
    # BASIC METRICS
    # ======================================================
    acc = accuracy_score(all_labels, all_preds)

    report_dict = classification_report(
        all_labels,
        all_preds,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(all_labels, all_preds)

    # ==========================
    # CLASSWISE METRICS CSV
    # ==========================
    metrics_rows = []

    for class_name, metrics in report_dict.items():
        if class_name in ["accuracy", "macro avg", "weighted avg"]:
            continue

        metrics_rows.append({
            "class": class_name,
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1-score"],
            "support": metrics["support"]
        })

    df = pd.DataFrame(metrics_rows)

    os.makedirs(output_dir, exist_ok=True)

    metrics_csv_path = os.path.join(output_dir, "test_classification_metrics.csv")
    df.to_csv(metrics_csv_path, index=False)

    # ======================================================
    # TOP-K ACCURACY
    # ======================================================
    top3 = np.mean([
        all_labels[i] in np.argsort(all_probs[i])[-3:]
        for i in range(len(all_labels))
    ])

    top5 = np.mean([
        all_labels[i] in np.argsort(all_probs[i])[-5:]
        for i in range(len(all_labels))
    ])

    # ======================================================
    # ROC CURVES (One-vs-Rest)
    # ======================================================
    n_classes = all_probs.shape[1]
    y_bin = label_binarize(all_labels, classes=range(n_classes))

    plt.figure(figsize=(8, 6))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:, i], all_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"Class {i} (AUC={roc_auc:.2f})")

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Multi-Class ROC Curve")
    plt.legend(fontsize=6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curves.png"))
    plt.close()

    # ======================================================
    # CONFUSION MATRIX
    # ======================================================
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
    plt.close()

    # ======================================================
    # EMBEDDING SPACE (PCA)
    # ======================================================
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(all_embeddings)

    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(
        reduced[:, 0],
        reduced[:, 1],
        c=all_labels,
        cmap="tab20",
        s=10
    )
    plt.colorbar(scatter)
    plt.title("Embedding Space (PCA)")
    plt.savefig(os.path.join(output_dir, "embedding_pca.png"))
    plt.close()

    # ======================================================
    # ERROR VISUALIZATION
    # ======================================================
    # errors_dir = os.path.join(output_dir, "misclassified")
    # os.makedirs(errors_dir, exist_ok=True)

    # error_indices = np.where(all_preds != all_labels)[0][:50]

    # for idx in error_indices:
    #     # You need dataset to return path for this to work properly
    #     pass  # Implement if dataset returns image paths

    # ======================================================
    # SAVE SUMMARY CSV
    # ======================================================
    summary_df = pd.DataFrame([{
        "accuracy": acc,
        "macro_f1": report_dict["macro avg"]["f1-score"],
        "weighted_f1": report_dict["weighted avg"]["f1-score"],
        "top3_accuracy": top3,
        "top5_accuracy": top5
    }])

    summary_df.to_csv(os.path.join(output_dir, "test_summary_metrics.csv"), index=False)

    # ======================================================
    # LOGGING
    # ======================================================
    if logger:
        logger.info(f"Accuracy: {acc:.4f}")
        logger.info(f"Top-3 Accuracy: {top3:.4f}")
        logger.info(f"Top-5 Accuracy: {top5:.4f}")
        logger.info("Evaluation upgraded to publication-grade.")

    return {
        "accuracy": acc,
        "top3": top3,
        "top5": top5
    }