import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from torch.utils.data import DataLoader

def evaluate_model(model, dataloader, device):
    """Evaluate the model on the given dataloader"""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            tabular = batch['tabular'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images, tabular)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted')
    recall = recall_score(all_labels, all_preds, average='weighted')
    f1 = f1_score(all_labels, all_preds, average='weighted')
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    
    return metrics, all_preds, all_labels

def plot_confusion_matrix(true_labels, predictions, class_names):
    """Plot confusion matrix"""
    cm = confusion_matrix(true_labels, predictions)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()

def analyze_misclassifications(dataset, true_labels, predictions, patient_ids):
    """Analyze which cases were misclassified"""
    misclassified_indices = np.where(np.array(true_labels) != np.array(predictions))[0]
    misclassified_data = []
    
    for idx in misclassified_indices:
        misclassified_data.append({
            'patient_id': patient_ids[idx],
            'true_label': true_labels[idx],
            'predicted_label': predictions[idx]
        })
    
    misclassified_df = pd.DataFrame(misclassified_data)
    return misclassified_df

def generate_evaluation_report(model, test_dataloader, class_names, device):
    """Generate a comprehensive evaluation report"""
    # Run evaluation
    metrics, all_preds, all_labels = evaluate_model(model, test_dataloader, device)
    
    # Get patient IDs for misclassification analysis
    all_patient_ids = []
    for batch in test_dataloader:
        all_patient_ids.extend(batch['patient_id'])
    
    # Plot confusion matrix
    plot_confusion_matrix(all_labels, all_preds, class_names)
    
    # Analyze misclassifications
    misclassified = analyze_misclassifications(test_dataloader.dataset, all_labels, all_preds, all_patient_ids)
    
    # Save misclassification report
    misclassified.to_csv('misclassified_cases.csv', index=False)
    
    # Print metrics
    print("Evaluation Metrics:")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")
    
    return metrics, misclassified