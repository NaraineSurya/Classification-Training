import os
import sys
import argparse
import torch
import shutil
import pandas as pd
from PIL import Image
from torchvision import transforms

from src.models.model_factory import get_model
from src.utils.config import load_yaml
from src.utils.logger import get_logger


# ==========================================================
# 1️⃣ Argument Parser
# ==========================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Model Inference Script")

    parser.add_argument("--model", type=str, required=True,
                        choices=["resnet18", "resnet50", "swint"],
                        help="Model name")

    parser.add_argument("--input_path", type=str, required=True,
                        help="Path to image OR folder")

    parser.add_argument("--config", type=str,
                        default="config/base_config.yaml",
                        help="Path to config file")

    return parser.parse_args()


# ==========================================================
# 2️⃣ Load Model
# ==========================================================
def load_model(model_name, config, device):
    config["model"]["name"] = model_name
    model = get_model(config)

    checkpoint_path = f"outputs/{model_name}/epoch_20.pth"

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model


# ==========================================================
# 3️⃣ Inference Function
# ==========================================================
def predict_image(model, image_path, transform, device, class_names):
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, pred = torch.max(probs, 1)

    predicted_class = class_names[pred.item()]
    confidence = confidence.item()

    return predicted_class, confidence


# ==========================================================
# 4️⃣ Main Inference Logic
# ==========================================================
def run_inference():
    args = parse_args()

    config = load_yaml(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger = get_logger("logs/inference", "inference")
    logger.info("Starting inference...")
    logger.info(f"Model: {args.model}")
    logger.info(f"Input Path: {args.input_path}")
    logger.info(f"Device: {device}")

    # Load model
    model = load_model(args.model, config, device)

    # Image transforms
    transform = transforms.Compose([
        transforms.Resize((config["dataset"]["image_size"],
                           config["dataset"]["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std=[0.229,0.224,0.225])
    ])

    # Load class names from training folder
    train_path = os.path.join(config["dataset"]["prepared_path"], "train")
    class_names = sorted(os.listdir(train_path))

    output_dir = "inference_output"
    os.makedirs(output_dir, exist_ok=True)

    results = []

    # ===============================
    # Single Image
    # ===============================
    if os.path.isfile(args.input_path):

        pred_class, conf = predict_image(
            model, args.input_path, transform, device, class_names
        )

        filename = os.path.basename(args.input_path)
        name, ext = os.path.splitext(filename)

        new_name = f"{name}_{pred_class}{ext}"
        output_path = os.path.join(output_dir, new_name)

        shutil.copy(args.input_path, output_path)

        logger.info(f"Prediction: {pred_class} ({conf:.4f})")
        logger.info(f"Saved: {output_path}")

        results.append({
            "image": filename,
            "prediction": pred_class,
            "confidence": conf
        })

    # ===============================
    # Folder of Images
    # ===============================
    elif os.path.isdir(args.input_path):

        for file in os.listdir(args.input_path):

            if file.lower().endswith((".png", ".jpg", ".jpeg")):

                image_path = os.path.join(args.input_path, file)

                pred_class, conf = predict_image(
                    model, image_path, transform, device, class_names
                )

                name, ext = os.path.splitext(file)
                new_name = f"{name}_{pred_class}{ext}"
                output_path = os.path.join(output_dir, new_name)

                shutil.copy(image_path, output_path)

                results.append({
                    "image": file,
                    "prediction": pred_class,
                    "confidence": conf
                })

        logger.info(f"Processed {len(results)} images.")

    else:
        raise ValueError("Invalid input path")

    # Save CSV results
    if results:
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(output_dir, f"{args.model}_inference_results.csv"),
                  index=False)
        logger.info("Inference CSV saved.")

    logger.info("Inference completed successfully.")


# ==========================================================
# 5️⃣ Entry
# ==========================================================
if __name__ == "__main__":
    run_inference()