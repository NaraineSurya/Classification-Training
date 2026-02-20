import torch.nn as nn
import torchvision.models as models

def get_model(config):
    name = config["model"]["name"]
    num_classes = config["dataset"]["num_classes"]

    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    elif name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    elif name == "swint":
        model = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)

    else:
        raise ValueError("Model not supported")

    # Freeze backbone
    if config["training"]["freeze_backbone"]:
        for param in model.parameters():
            param.requires_grad = False

    # Replace head
    if "resnet" in name:
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)

    elif name == "swint":
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)

    return model