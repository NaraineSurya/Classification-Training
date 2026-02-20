food101-classification/
│
├── configs/
│   ├── base_config.yaml
│   ├── resnet18.yaml
│   ├── resnet50.yaml
│   └── swint.yaml
│
├── data/
│   ├── raw/                  # original 20-class dataset (1k images each)
│   ├── processed/            # after one-time split + augmentation
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── splits.json           # stored stratified splits
│
├── logs/
│   ├── resnet18/
│   ├── resnet50/
│   └── swint/
│
├── outputs/
│   ├── resnet18/
│   │   ├── checkpoints/
│   │   ├── metrics.csv
│   │   ├── test_metrics.csv
│   │   ├── confusion_matrix.png
│   │   └── curves.png
│   ├── resnet50/
│   └── swint/
│
├── notebooks/
│   ├── inference_resnet18.ipynb
│   ├── inference_resnet50.ipynb
│   ├── inference_swint.ipynb
│   └── model_comparison.ipynb
│
├── src/
│   ├── data/
│   │   ├── split_dataset.py
│   │   ├── augment_dataset.py
│   │   └── dataset.py
│   │
│   ├── models/
│   │   ├── model_factory.py
│   │   └── classifier_head.py
│   │
│   ├── engine/
│   │   ├── trainer.py
│   │   ├── evaluator.py
│   │   └── inference.py
│   │
│   ├── utils/
│   │   ├── logger.py
│   │   ├── metrics.py
│   │   ├── plots.py
│   │   └── seed.py
│   │
│   └── main.py
│
├── requirements.txt
└── README.md



```
raw/
   class1/
   class2/

processed/     <- stratified split happens once
   train/
   val/
   test/

prepared/
   train/      <- augmented + original train
   val/
   test/
```


```
prepared/
   train/
       class1/
           img1.jpg
           img1_brightness_high.jpg
           img1_gamma_low.jpg
   debug_augment_output/
       class1/
           img1_brightness_high.jpg

```

```
RAW DATA
   ↓
Stratified Split (once)
   ↓
data/processed/{train,val,test}
   ↓
Augmentation (train only)
   ↓
data/prepared/train (augmented)
data/prepared/val (copied)
data/prepared/test (copied)
   ↓
Training
   ↓
Validation checkpoints
   ↓
Test evaluation
```


outputs/
 ├── resnet18/
 │    ├── test_classification_metrics.csv
 │    ├── test_summary_metrics.csv
 │    ├── confusion_matrix.png
 │    ├── model_info.csv
 │
 ├── resnet50/
 ├── swint/