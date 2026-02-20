import os
import json
import shutil
import random
from sklearn.model_selection import train_test_split

def stratified_split(config):
    raw_path = config["dataset"]["raw_path"]
    processed_path = config["dataset"]["processed_path"]
    splits_file = config["dataset"]["splits_file"]
    seed = config["dataset"]["seed"]

    if os.path.exists(splits_file):
        print("Split already exists. Skipping split.")
        return

    os.makedirs(processed_path, exist_ok=True)

    split_dict = {}

    for class_name in os.listdir(raw_path):
        class_path = os.path.join(raw_path, class_name)
        images = os.listdir(class_path)

        train_val, test = train_test_split(
            images,
            test_size=config["dataset"]["test_split"],
            random_state=seed
        )
        
        val_size_adjusted = config["dataset"]["val_split"] / (
            config["dataset"]["train_split"] + config["dataset"]["val_split"]
        )

        train, val = train_test_split(
            train_val,
            test_size=val_size_adjusted,
            random_state=seed
        )

        split_dict[class_name] = {
            "train": train,
            "val": val,
            "test": test
        }

        for split in ["train", "val", "test"]:
            split_dir = os.path.join(processed_path, split, class_name)
            os.makedirs(split_dir, exist_ok=True)

            for img in split_dict[class_name][split]:
                src = os.path.join(class_path, img)
                dst = os.path.join(split_dir, img)
                shutil.copy2(src, dst)

    with open(splits_file, "w") as f:
        json.dump(split_dict, f, indent=4)

    print("Stratified split completed.")