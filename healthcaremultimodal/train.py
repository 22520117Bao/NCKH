import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
from datetime import datetime

# Import from your project
from utils.dataset import CancerDataset
from config import TRAIN_CONFIG, IMAGE_CONFIG, PROCESSED_CSV_PATH, PROCESSED_IMAGES_DIR
from models.multimodal_model import MultimodalCancerModel
from evaluate import evaluate_model

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device, save_dir='checkpoints'):
    """
    Train the multimodal cancer diagnosis model
    
    Args:
        model: The model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        num_epochs: Number of epochs to train for
        device: Device to train on (cpu or cuda)
        save_dir: Directory to save model checkpoints
    
    Returns:
        model: The trained model
        history: Dictionary containing training and validation metrics
    """
    # Create checkpoint directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialize history dictionary to track metrics
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }
    
    # Track best model
    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    
    # Start training
    start_time = time.time()
    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)
        
        # Training phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        # Progress bar for training
        pbar = tqdm(train_loader, desc=f'Training Epoch {epoch+1}')
        for batch in pbar:
            # Get data
            images = batch['image'].to(device)
            tabular = batch['tabular'].to(device)
            labels = batch['label'].to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward pass
            with torch.set_grad_enabled(True):
                outputs = model(images, tabular)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                
                # Backward pass and optimize
                loss.backward()
                optimizer.step()
            
            # Update statistics
            running_loss += loss.item() * images.size(0)
            running_corrects += torch.sum(preds == labels.data).item()
            
            # Update progress bar
            pbar.set_postfix({'batch_loss': loss.item()})
        
        # Calculate epoch training metrics
        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_acc = running_corrects / len(train_loader.dataset)
        
        # Validation phase
        val_metrics, _, _ = evaluate_model(model, val_loader, device)
        epoch_val_loss = criterion(model(val_loader['image'].to(device), 
                                       val_loader['tabular'].to(device)), 
                                  val_loader['label'].to(device)).item()
        epoch_val_acc = val_metrics['accuracy']
        
        # Update scheduler
        scheduler.step(epoch_val_loss)
        
        # Print epoch results
        print(f'Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f}')
        print(f'Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}')
        
        # Update history
        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(epoch_val_acc)
        
        # Save best model
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch
            patience_counter = 0
            
            # Save checkpoint
            checkpoint_path = os.path.join(save_dir, f'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_val_loss,
            }, checkpoint_path)
            print(f'Saved new best model at epoch {epoch+1}')
        else:
            patience_counter += 1
            
        # Early stopping
        if patience_counter >= TRAIN_CONFIG['early_stopping_patience']:
            print(f'Early stopping triggered after {epoch+1} epochs')
            break
    
    # Calculate total training time
    time_elapsed = time.time() - start_time
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best validation loss: {best_val_loss:.4f} at epoch {best_epoch+1}')
    
    # Load best model
    checkpoint = torch.load(os.path.join(save_dir, f'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Plot training curves
    plot_training_curves(history)
    
    return model, history

def plot_training_curves(history):
    """Plot training and validation losses and accuracies"""
    plt.figure(figsize=(12, 5))
    
    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Training Loss')
    plt.plot(history['val_loss'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    
    # Plot accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Training Accuracy')
    plt.plot(history['val_acc'], label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    plt.close()

def main():
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Set device
    device = torch.device(TRAIN_CONFIG['device'] if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Define transformations for images
    data_transforms = transforms.Compose([
        transforms.Resize(IMAGE_CONFIG['target_size']),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_CONFIG['normalize_mean'], IMAGE_CONFIG['normalize_std'])
    ])
    
    # Create datasets
    train_dataset = CancerDataset(
        csv_path=os.path.join(os.path.dirname(PROCESSED_CSV_PATH), 'train.csv'),
        image_dir=PROCESSED_IMAGES_DIR,
        transform=data_transforms
    )
    
    val_dataset = CancerDataset(
        csv_path=os.path.join(os.path.dirname(PROCESSED_CSV_PATH), 'val.csv'),
        image_dir=PROCESSED_IMAGES_DIR,
        transform=data_transforms
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=TRAIN_CONFIG['batch_size'],
        shuffle=True, 
        num_workers=4
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=TRAIN_CONFIG['batch_size'],
        shuffle=False, 
        num_workers=4
    )
    
    # Get tabular feature dimension from first sample
    sample = train_dataset[0]
    tabular_dim = sample['tabular'].shape[0]
    
    # Initialize model
    model = MultimodalCancerModel(
        tabular_dim=tabular_dim,
        num_classes=TRAIN_CONFIG['num_classes'],
        dropout_rate=TRAIN_CONFIG['dropout_rate']
    ).to(device)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(), 
        lr=TRAIN_CONFIG['learning_rate'],
        weight_decay=TRAIN_CONFIG['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.1, patience=3, verbose=True
    )
    
    # Train model
    trained_model, history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=TRAIN_CONFIG['num_epochs'],
        device=device,
        save_dir='checkpoints'
    )
    
    # Save final model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_model_path = f"model_final_{timestamp}.pth"
    torch.save(trained_model.state_dict(), final_model_path)
    print(f"Saved final model to {final_model_path}")

if __name__ == "__main__":
    main()