import os
import argparse
from utils.preprocessing import preprocess_csv, preprocess_images, create_train_val_split
from config import RAW_CSV_PATH, RAW_IMAGES_DIR, PROCESSED_CSV_PATH, PROCESSED_IMAGES_DIR, IMAGE_CONFIG
import torch
from models.multimodal_model import MultimodalCancerModel
from evaluate import generate_evaluation_report
from utils.dataset import CancerDataset
from torch.utils.data import DataLoader
from torchvision import transforms

def main():
    parser = argparse.ArgumentParser(description='Cancer Diagnosis Multimodal Pipeline')
    parser.add_argument('--mode', type=str, default='train', choices=['preprocess', 'train', 'evaluate', 'all'],
                        help='Mode to run the pipeline in')
    args = parser.parse_args()
    
    # Step 1: Preprocess data
    if args.mode in ['preprocess', 'all']:
        print("Preprocessing data...")
        print("Processing CSV data...")
        preprocess_csv(RAW_CSV_PATH, PROCESSED_CSV_PATH)
        
        print("Processing images...")
        preprocess_images(RAW_IMAGES_DIR, PROCESSED_IMAGES_DIR, target_size=IMAGE_CONFIG['target_size'])
        
        print("Creating train/val split...")
        create_train_val_split(PROCESSED_CSV_PATH)
        
        print("Preprocessing complete!")
    
    # Step 2: Train model
    if args.mode in ['train', 'all']:
        print("Training model...")
        # Import and run train.py's main function
        from train import main as train_main
        train_main()
        print("Training complete!")
    
    # Step 3: Evaluate model
    if args.mode in ['evaluate', 'all']:
        print("Evaluating model...")
        
        # Load model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Determine tabular dimension from a sample
        transform = transforms.Compose([
            transforms.Resize(IMAGE_CONFIG['target_size']),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_CONFIG['normalize_mean'], IMAGE_CONFIG['normalize_std'])
        ])
        
        # Create test dataset
        test_dataset = CancerDataset(
            csv_path=os.path.join(os.path.dirname(PROCESSED_CSV_PATH), 'val.csv'),  # Using val as test for example
            image_dir=PROCESSED_IMAGES_DIR,
            transform=transform
        )
        
        # Get tabular dimension from a sample
        sample = test_dataset[0]
        tabular_dim = sample['tabular'].shape[0]
        
        # Create test dataloader
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=4)
        
        # Load the trained model
        model = MultimodalCancerModel(tabular_dim=tabular_dim, num_classes=5).to(device)
        model.load_state_dict(torch.load('checkpoints/best_model.pth')['model_state_dict'])
        
        # Define class names (modify as needed)
        class_names = ['Type1', 'Type2', 'Type3', 'Type4', 'Type5']  # Replace with actual cancer types
        
        # Generate evaluation report
        metrics, misclassified = generate_evaluation_report(model, test_loader, class_names, device)
        print("Evaluation complete!")

if __name__ == "__main__":
    main()