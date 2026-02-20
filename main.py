import os 
import shutil


from src.utils.logger import get_logger
from src.utils.config import load_yaml
from src.utils.model_factory import get_model

from src.data_prep.split_dataset import stratified_split
from src.data_prep.augmentation import run_augmentation
from src.data_prep.data_loader import build_dataloaders

from src.engine.trainer import Trainer
from src.engine.evaluator import evaluate



def prepare_validation_and_test(config):
    """
    Copies val and test splits from processed → prepared
    (augmentation is only applied to train)
    """
    processed_path = config["dataset"]["processed_path"]
    prepared_path = config["dataset"]["prepared_path"]

    for split in ["val", "test"]:
        src_split = os.path.join(processed_path, split)
        dst_split = os.path.join(prepared_path, split)

        if os.path.exists(dst_split):
            continue

        print(f"Copying {split} set to prepared directory...")
        shutil.copytree(src_split, dst_split)




def main():
    try:

        base_config_path = "./config/base_config.yaml"
        config = load_yaml(base_config_path)

        model_name = config["model"]["name"]
        model = get_model(config)

        # ============================
        # LOGGER
        # ============================
        logger = get_logger(f"logs/{config['model']['name']}",
                            config["model"]["name"])
        logger.info("Starting pipeline...")
        logger.info("Loaded configuration:")
        # logger.info(config)    


        # ============================
        # 1️⃣ Stratified Split (One Time)
        # ============================
        logger.info("Running dataset split...")
        stratified_split(config)

        # ============================
        # 2️⃣ Augmentation (One Time)
        # ============================
        logger.info("Running augmentation...")
        run_augmentation(config)


        # ============================
        # 3️⃣ Prepare Val/Test (No Augmentation)
        # ============================
        prepare_validation_and_test(config)


        # ============================
        # 4️⃣ Data Loaders
        # ============================
        logger.info("Building dataloaders...")
        train_loader, val_loader, test_loader = build_dataloaders(config)


        # ============================
        # 5️⃣ Model
        # ============================
        logger.info(f"Loading model: {model_name}")
        model = get_model(config)


        # ============================
        # 6️⃣ Training
        # ============================
        output_dir = f"outputs/{model_name}"
        os.makedirs(output_dir, exist_ok=True)

        trainer = Trainer(model, config, logger)

        logger.info("Starting training...")
        trainer.train(train_loader, val_loader, output_dir)

        # ============================
        # 7️⃣ Testing
        # ============================
        logger.info("Running evaluation on test set...")
        evaluate(model, test_loader, output_dir, config=config, logger=logger)

        logger.info("Pipeline completed successfully.")

    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}")

if __name__ == "__main__":
    main()


