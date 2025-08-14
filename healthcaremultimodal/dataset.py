import os
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
import torch
from PIL import Image

class CancerDataset(Dataset):
    def __init__(self, csv_path, image_dir, transform=None):
        """
        Args:
            csv_path (string): Path to the CSV file with patient data
            image_dir (string): Directory with X-ray images
            transform (callable, optional): Optional transform to be applied on images
        """
        self.patient_data = pd.read_csv(csv_path)
        self.image_dir = image_dir
        self.transform = transform
        
    def __len__(self):
        return len(self.patient_data)
    
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        # Get patient ID and use it to find the corresponding image
        patient_id = self.patient_data.iloc[idx]['patient_id']
        img_name = os.path.join(self.image_dir, f"{patient_id}.png")  # Adjust extension as needed
        
        # Load image
        image = Image.open(img_name).convert('RGB')
        if self.transform:
            image = self.transform(image)
            
        # Get tabular features from CSV
        tabular_features = torch.tensor(
            self.patient_data.iloc[idx].drop(['patient_id', 'cancer_type']).values.astype(np.float32)
        )
        
        # Get label
        cancer_type = self.patient_data.iloc[idx]['cancer_type']
        label = torch.tensor(cancer_type)
        
        return {
            'image': image,
            'tabular': tabular_features,
            'label': label,
            'patient_id': patient_id
        }