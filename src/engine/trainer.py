import os
import torch
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from tqdm import tqdm

import traceback


class Trainer:

    def __init__(self, model, config, logger):
        self.model = model
        self.config = config
        self.logger = logger
        self.device = torch.device(config["device"])
        self.model.to(self.device)

    # =========================================================
    # TRAIN LOOP
    # =========================================================

    def train(self, train_loader, val_loader, output_dir):
        try:
            os.makedirs(os.path.join(output_dir, "checkpoints"), exist_ok=True)

            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=self.config["training"]["lr"],
                weight_decay=self.config["training"]["weight_decay"]
            )

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.config["training"]["epochs"]
            )

            criterion = torch.nn.CrossEntropyLoss()
            metrics_log = []

            epochs = self.config["training"]["epochs"]
            final_ckpt_path = os.path.join(
                output_dir, "checkpoints", f"epoch_{epochs}.pth"
            )
            
            if os.path.exists(final_ckpt_path):
                self.logger.info(f"Final checkpoint {final_ckpt_path} already exists. Skipping training.")
                return # Exit the function early

            self.logger.info("Hyperparameters:")
            for k, v in self.config["training"].items():
                self.logger.info(f"{k}: {v}")


            with tqdm(total=epochs, desc="Training Progress") as pbar:

                for epoch in range(epochs):

                    ckpt_path = os.path.join(
                            output_dir,
                            "checkpoints",
                            f"epoch_{epoch+1}.pth"
                        )

                    train_loss, train_acc = self._train_epoch(train_loader, optimizer, criterion)
                    val_loss, val_acc = self._validate(val_loader, criterion)

                    scheduler.step()

                    metrics_log.append({
                        "epoch": epoch + 1,
                        "train_loss": train_loss,
                        "train_acc": train_acc,
                        "val_loss": val_loss,
                        "val_acc": val_acc
                    })

                    # Update progress bar
                    pbar.set_postfix({
                        "TrainLoss": f"{train_loss:.3f}",
                        "ValLoss": f"{val_loss:.3f}",
                        "ValAcc": f"{val_acc:.3f}"
                    })
                    pbar.update(1)

                    # Save checkpoint
                    if (epoch + 1) % self.config["training"]["save_every"] == 0:
                        ckpt_path = os.path.join(
                            output_dir,
                            "checkpoints",
                            f"epoch_{epoch+1}.pth"
                        )
                        torch.save(self.model.state_dict(), ckpt_path)
                        self.logger.info(f"Checkpoint saved: {ckpt_path}")

            self.save_metrics_csv(metrics_log, output_dir)
            self.plot_curves(metrics_log, output_dir)

            self.logger.info("Training completed.")

        except Exception as e:
            self.logger.error(f"Error during training: {e} -> {traceback.format_exc()}")
            raise e
        
    # =========================================================
    # TRAIN EPOCH
    # =========================================================
    def _train_epoch(self, loader, optimizer, criterion):
        try:
            self.model.train()

            running_loss = 0.0
            correct = 0
            total = 0

            self.logger.info("Training started.")
            # for images, labels in tqdm(loader, desc="Training", leave=False):
            for images, labels in loader:

                images = images.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()

                outputs = self.model(images)
                loss = criterion(outputs, labels)

                loss.backward()
                optimizer.step()

                running_loss += loss.item() * images.size(0)

                _, predicted = torch.max(outputs, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

            self.logger.info("Training completed.")
            epoch_loss = running_loss / total
            epoch_acc = correct / total

            return epoch_loss, epoch_acc
        except Exception as e:
            self.logger.error(f"Error during training epoch: {e} -> {traceback.format_exc()}")
            raise e
        
    # =========================================================
    # VALIDATION
    # =========================================================
    def _validate(self, loader, criterion):
        try:
            self.model.eval()

            running_loss = 0.0
            correct = 0
            total = 0

            with torch.no_grad():
                # for images, labels in tqdm(loader, desc="Validation", leave=False):
                for images, labels in loader:

                    images = images.to(self.device)
                    labels = labels.to(self.device)

                    outputs = self.model(images)
                    loss = criterion(outputs, labels)

                    running_loss += loss.item() * images.size(0)

                    _, predicted = torch.max(outputs, 1)
                    correct += (predicted == labels).sum().item()
                    total += labels.size(0)

            epoch_loss = running_loss / total
            epoch_acc = correct / total

            return epoch_loss, epoch_acc
        except Exception as e:  
            self.logger.error(f"Error during validation: {e} -> {traceback.format_exc()}")
            raise e
         
    # =========================================================
    # SAVE METRICS CSV
    # =========================================================
    def save_metrics_csv(self, metrics_log, output_dir):
        try:
            df = pd.DataFrame(metrics_log)
            csv_path = os.path.join(output_dir, "metrics.csv")
            df.to_csv(csv_path, index=False)

            self.logger.info(f"Metrics saved to {csv_path}")
        except Exception as e:
            self.logger.error(f"Error saving metrics CSV: {e} -> {traceback.format_exc()}")
            raise e
        
    # # =========================================================
    # # PLOT CURVES
    # # =========================================================
    # def plot_curves(self, metrics_log, output_dir):
    #     try:
    #         df = pd.DataFrame(metrics_log)

    #         plt.figure(figsize=(12, 5))

    #         # Loss Plotvice(config["device"])
    #         self.model.to(self.device)
    #     except Exception as e:
    #         self.logger.error(f"Error during Trainer initialization: {e} -> {traceback.format_exc()}")
    #         raise e

    # =========================================================
    # PLOT CURVES
    # =========================================================
    def plot_curves(self, metrics_log, output_dir):
        try:
            df = pd.DataFrame(metrics_log)

            plt.figure(figsize=(12, 5))

            # Loss Plot
            plt.subplot(1, 2, 1)
            plt.plot(df["epoch"], df["train_loss"], label="Train Loss")
            plt.plot(df["epoch"], df["val_loss"], label="Val Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Loss Curve")
            plt.legend()

            # Accuracy Plot
            plt.subplot(1, 2, 2)
            plt.plot(df["epoch"], df["train_acc"], label="Train Acc")
            plt.plot(df["epoch"], df["val_acc"], label="Val Acc")
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy")
            plt.title("Accuracy Curve")
            plt.legend()

            plt.tight_layout()

            plot_path = os.path.join(output_dir, "training_curves.png")
            plt.savefig(plot_path)
            plt.close()

            self.logger.info(f"Training curves saved to {plot_path}")
        except Exception as e:
            self.logger.error(f"Error plotting curves: {e} -> {traceback.format_exc()}")
            raise e