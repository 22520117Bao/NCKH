import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')

# Data paths
RAW_CSV_PATH = os.path.join(RAW_DATA_DIR, 'csv', 'patient_data.csv')
RAW_IMAGES_DIR = os.path.join(RAW_DATA_DIR, 'images')
PROCESSED_CSV_PATH = os.path.join(PROCESSED_DATA_DIR, 'patient_data_processed.csv')
PROCESSED_IMAGES_DIR = os.path.join(PROCESSED_DATA_DIR, 'images')

# Model parameters
MODEL_CONFIG = {
    'image_model': 'resnet50',  # Options: 'resnet50', 'densenet121', 'efficientnet-b0'
    'image_embedding_dim': 1024,
    'tabular_embedding_dim': 256,
    'fusion_output_dim': 512,
    'dropout_rate': 0.3,
    'num_classes': 5,  # Number of cancer types to classify
}

# Training parameters
TRAIN_CONFIG = {
    'batch_size': 32,
    'learning_rate': 0.001,
    'num_epochs': 50,
    'early_stopping_patience': 5,
    'weight_decay': 1e-5,
    'device': 'cuda',  # 'cuda' or 'cpu'
}

# Image preprocessing parameters
IMAGE_CONFIG = {
    'target_size': (224, 224),
    'normalize_mean': [0.485, 0.456, 0.406],  # ImageNet mean
    'normalize_std': [0.229, 0.224, 0.225],   # ImageNet std
}