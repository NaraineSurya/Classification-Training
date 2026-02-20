import os
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def build_dataloaders(config):

    prepared_path = config["dataset"]["prepared_path"]
    image_size = config["dataset"]["image_size"]
    batch_size = config["training"]["batch_size"]

    # =========================
    # TRANSFORMS
    # =========================
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    common_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        normalize
    ])

    # =========================
    # DATASETS
    # =========================
    train_dataset = datasets.ImageFolder(
        os.path.join(prepared_path, "train"),
        transform=common_transform
    )

    val_dataset = datasets.ImageFolder(
        os.path.join(prepared_path, "val"),
        transform=common_transform
    )

    test_dataset = datasets.ImageFolder(
        os.path.join(prepared_path, "test"),
        transform=common_transform
    )

    # =========================
    # DATALOADERS
    # =========================
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader