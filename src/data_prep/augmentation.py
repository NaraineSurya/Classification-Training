import cv2
import numpy as np

def brightness_high(img):
    return cv2.convertScaleAbs(img, alpha=1.5, beta=30)

def brightness_low(img):
    return cv2.convertScaleAbs(img, alpha=0.5, beta=-30)

def gamma_high(img):
    gamma = 1.5
    invGamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** invGamma * 255 for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(img, table)

def gamma_low(img):
    gamma = 0.7
    invGamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** invGamma * 255 for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(img, table)

def yellow_light(img):
    yellow_overlay = np.full(img.shape, (0, 255, 255), dtype=np.uint8)
    return cv2.addWeighted(img, 0.8, yellow_overlay, 0.2, 0)

def blur(img):
    return cv2.GaussianBlur(img, (5,5), 0)

def flip(img):
    return cv2.flip(img, 1)

def crop(img):
    h, w, _ = img.shape
    crop_size = int(0.8 * min(h, w))
    start_x = np.random.randint(0, w - crop_size)
    start_y = np.random.randint(0, h - crop_size)
    cropped = img[start_y:start_y+crop_size, start_x:start_x+crop_size]
    return cv2.resize(cropped, (w, h))


from concurrent.futures import ThreadPoolExecutor
import random
import os
import shutil

AUGMENT_FUNCS = {
    "brightness_high": brightness_high,
    "brightness_low": brightness_low,
    "gamma_high": gamma_high,
    "gamma_low": gamma_low,
    "yellow_light": yellow_light,
    "blur": blur,
    "flip": flip,
    "crop": crop
}


def augment_class(class_name, config):
    processed_train = os.path.join(config["dataset"]["processed_path"], "train", class_name)
    prepared_train = os.path.join(config["dataset"]["prepared_path"], "train", class_name)
    debug_folder = os.path.join(config["dataset"]["prepared_path"],
                                "debug_augment_output", class_name)

    os.makedirs(prepared_train, exist_ok=True)
    if config["augmentation"]["debug_save"]:
        os.makedirs(debug_folder, exist_ok=True)

    images = os.listdir(processed_train)

    # Copy original images
    for img in images:
        shutil.copy2(os.path.join(processed_train, img),
                     os.path.join(prepared_train, img))

    for aug_name, func in AUGMENT_FUNCS.items():

        pct_key = aug_name + "_pct"
        if pct_key not in config["augmentation"]:
            continue

        pct = config["augmentation"][pct_key]
        num_samples = int(len(images) * pct)

        sampled_images = random.sample(images, num_samples)

        for idx, img_name in enumerate(sampled_images):

            img_path = os.path.join(processed_train, img_name)
            img = cv2.imread(img_path)

            seed = config["augmentation"]["seeds"][idx % len(config["augmentation"]["seeds"])]
            random.seed(seed)
            np.random.seed(seed)

            aug_img = func(img)

            new_name = f"{img_name.split('.')[0]}_{aug_name}.jpg"
            save_path = os.path.join(prepared_train, new_name)
            cv2.imwrite(save_path, aug_img)

            if config["augmentation"]["debug_save"]:
                debug_path = os.path.join(debug_folder, new_name)
                cv2.imwrite(debug_path, aug_img)


def check_dataset_balance(train_path, imbalance_threshold=1.5):

    class_counts = {}

    for cls in os.listdir(train_path):
        cls_path = os.path.join(train_path, cls)
        if not os.path.isdir(cls_path):
            continue

        images = [
            f for f in os.listdir(cls_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        class_counts[cls] = len(images)

    if not class_counts:
        print("No classes found in training directory.")
        return

    max_count = max(class_counts.values())
    min_count = min(class_counts.values())

    imbalance_ratio = max_count / max(min_count, 1)

    print("\n📊 Dataset Distribution:")
    for cls, count in class_counts.items():
        print(f"{cls}: {count}")

    print(f"\nImbalance Ratio: {imbalance_ratio:.2f}")

    if imbalance_ratio > imbalance_threshold:
        print("⚠️ Dataset is IMBALANCED.")
    else:
        print("✅ Dataset is balanced.")

    return class_counts, imbalance_ratio


def run_augmentation(config):

    if not config["augmentation"]["apply_once"]:
        return

    prepared_train = os.path.join(config["dataset"]["prepared_path"], "train")

    if os.path.exists(prepared_train):
        print("Augmentation already prepared. Skipping.")
        check_dataset_balance(prepared_train)
        return

    classes = os.listdir(os.path.join(config["dataset"]["processed_path"], "train"))

    with ThreadPoolExecutor(max_workers=8) as executor:
        executor.map(lambda cls: augment_class(cls, config), classes)

    # ✅ Check balance after augmentation
    check_dataset_balance(prepared_train)

    print("Augmentation completed.")