import logging
import os

def get_logger(log_dir, model_name):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(model_name)
    logger.setLevel(logging.INFO)

    fh = logging.FileHandler(f"{log_dir}/training.log")
    formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(message)s"
    )
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    
    return logger