import os
import sys

# Get project root (two levels up from notebook)
PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))

# Add to PYTHONPATH
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

print("Project Root:", PROJECT_ROOT)


import os
import json
import time
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
    cohen_kappa_score,
    matthews_corrcoef,
)

from torch.utils.data import DataLoader
from torchvision import datasets, transforms



from src.utils.model_factory import get_model
from src.utils.config import load_yaml


def load_trained_model(model_name):
    config = base_config.copy()
    config["model"]["name"] = model_name
    
    model = get_model(config)
    checkpoint = torch.load(f"/home/smartan/Downloads/Surya_Narayanan/Classification_training/outputs/{model_name}/checkpoints/epoch_20.pth", map_location=DEVICE)
    
    # Since you saved only state_dict
    model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    
    return model

def evaluate_model(model, model_name):
    
    all_preds = []
    all_labels = []
    all_probs = []

    start_time = time.time()

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    end_time = time.time()

    total_time = end_time - start_time
    latency = total_time / len(test_dataset)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average=None
    )

    macro_f1 = np.mean(f1)
    micro_f1 = precision_recall_fscore_support(
        all_labels, all_preds, average="micro"
    )[2]

    kappa = cohen_kappa_score(all_labels, all_preds)
    mcc = matthews_corrcoef(all_labels, all_preds)

    try:
        roc_auc = roc_auc_score(
            torch.nn.functional.one_hot(torch.tensor(all_labels), num_classes),
            all_probs,
            multi_class="ovr"
        )
    except:
        roc_auc = None

    model_size = os.path.getsize(f"/home/smartan/Downloads/Surya_Narayanan/Classification_training/outputs/{model_name}/checkpoints/epoch_20.pth") / (1024*1024)
    param_count = sum(p.numel() for p in model.parameters())

    results = {
        "model": model_name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "kappa": kappa,
        "mcc": mcc,
        "roc_auc": roc_auc,
        "latency_per_image_sec": latency,
        "model_size_MB": model_size,
        "parameter_count": param_count,
    }

    return results, precision, recall, f1, all_labels, all_preds


def plot_conf_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12,10))
    sns.heatmap(cm, annot=False, cmap="Blues")
    plt.title(f"{model_name} Confusion Matrix")
    plt.savefig(f"../comparison_outputs/{model_name}/conf_matrix_test.png")
    plt.show()


def benchmark_latency(model):
    dummy = torch.randn(1,3,224,224).to(DEVICE)
    for _ in range(20):
        model(dummy)

    torch.cuda.synchronize()
    start = time.time()
    for _ in range(100):
        model(dummy)
    torch.cuda.synchronize()
    end = time.time()

    return (end-start)/100



IMAGE_SIZE = 224
BATCH_SIZE = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406],
                         std=[0.229,0.224,0.225])
])

test_dataset = datasets.ImageFolder("/home/smartan/Downloads/Surya_Narayanan/Classification_training/data/prepared/test", transform=test_transform)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

class_names = test_dataset.classes
num_classes = len(class_names)



base_config = load_yaml("/home/smartan/Downloads/Surya_Narayanan/Classification_training/config/base_config.yaml")


models = ["resnet18", "resnet50", "swint"]

all_results = []
all_per_class_metrics = {}

for m in models:
    model = load_trained_model(m)
    results, precision, recall, f1, y_true, y_pred = evaluate_model(model, m)
    
    all_results.append(results)
    all_per_class_metrics[m] = {
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


df_results = pd.DataFrame(all_results)
df_results.to_csv("../comparison_outputs/model_comparison.csv", index=False)
print(df_results)


# Convert to DataFrame
df_results = pd.DataFrame(all_results)

# Convert units
df_results["latency_ms"] = df_results["latency_per_image_sec"] * 1000
df_results["params_million"] = df_results["parameter_count"] / 1e6

# Round for readability (paper-level formatting)
df_results_formatted = df_results.copy()
df_results_formatted = df_results_formatted[[
    "model",
    "accuracy",
    "macro_f1",
    "kappa",
    "mcc",
    "roc_auc",
    "latency_ms",
    "params_million",
    "model_size_MB"
]]

df_results_formatted = df_results_formatted.round({
    "accuracy": 4,
    "macro_f1": 4,
    "kappa": 4,
    "mcc": 4,
    "roc_auc": 4,
    "latency_ms": 2,
    "params_million": 2,
    "model_size_MB": 2
})

df_results_formatted = df_results_formatted.sort_values("accuracy", ascending=False)

df_results_formatted


# Save CSV
df_results_formatted.to_csv("../comparison_outputs/model_comparison_clean.csv", index=False)

# Save JSON
df_results_formatted.to_json("../comparison_outputs/model_comparison_clean.json", orient="records", indent=4)

# Save Markdown (for paper)
with open("../comparison_outputs/model_comparison_table.md", "w") as f:
    f.write(df_results_formatted.to_markdown(index=False))


plt.figure(figsize=(8,6))

for i in range(len(df_results)):
    plt.scatter(df_results["latency_ms"][i],
                df_results["accuracy"][i],
                s=150)
    plt.text(df_results["latency_ms"][i],
             df_results["accuracy"][i],
             df_results["model"][i])

plt.xlabel("Latency (ms per image)")
plt.ylabel("Top-1 Accuracy")
plt.title("Accuracy vs Latency Tradeoff")
plt.grid(True)
plt.savefig("../comparison_outputs/accuracy_vs_latency.png")
plt.show()


plt.figure(figsize=(8,6))

for i in range(len(df_results)):
    plt.scatter(df_results["model_size_MB"][i],
                df_results["accuracy"][i],
                s=150)
    plt.text(df_results["model_size_MB"][i],
             df_results["accuracy"][i],
             df_results["model"][i])

plt.xlabel("Model Size (MB)")
plt.ylabel("Top-1 Accuracy")
plt.title("Accuracy vs Model Size")
plt.grid(True)
plt.savefig("../comparison_outputs/accuracy_vs_size.png")
plt.show()


best_model = df_results_formatted.iloc[0]["model"]
print(f"🏆 Best Accuracy Model: {best_model}")

