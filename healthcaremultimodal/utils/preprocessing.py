import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import os
import cv2

def preprocess_csv(input_csv, output_csv):
    """Preprocess the EHR data from CSV file"""
    df = pd.read_csv(input_csv)
    
    # Separate numeric and categorical columns
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    
    # Keep patient_id and cancer_type for later use
    id_col = 'patient_id'
    target_col = 'cancer_type'
    
    # Handle missing values in numeric columns
    if len(numeric_cols) > 0:
        imputer = SimpleImputer(strategy='mean')
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
        
        # Normalize numeric data
        scaler = StandardScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
    
    # Handle categorical columns (excluding patient_id and cancer_type)
    cat_cols_to_process = [col for col in cat_cols if col not in [id_col, target_col]]
    if len(cat_cols_to_process) > 0:
        # Handle missing values
        df[cat_cols_to_process] = df[cat_cols_to_process].fillna('unknown')
        
        # One-hot encode categorical features
        encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')
        encoded_cats = encoder.fit_transform(df[cat_cols_to_process])
        encoded_df = pd.DataFrame(
            encoded_cats, 
            columns=encoder.get_feature_names_out(cat_cols_to_process)
        )
        
        # Combine with original data
        df = pd.concat([
            df[[id_col, target_col]], 
            df[numeric_cols], 
            encoded_df
        ], axis=1)
    
    # Save processed data
    df.to_csv(output_csv, index=False)
    return df

def preprocess_images(input_dir, output_dir, target_size=(224, 224)):
    """Preprocess X-ray images by resizing and normalizing"""
    os.makedirs(output_dir, exist_ok=True)
    
    for img_file in os.listdir(input_dir):
        if img_file.endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(input_dir, img_file)
            
            # Read image
            img = cv2.imread(img_path)
            
            # Resize
            img_resized = cv2.resize(img, target_size)
            
            # Normalize to [0,1]
            img_normalized = img_resized / 255.0
            
            # Save processed image
            output_path = os.path.join(output_dir, img_file)
            cv2.imwrite(output_path, img_normalized * 255)  # Scale back for saving
    
    return True

def create_train_val_split(csv_path, train_ratio=0.8, random_state=42):
    """Split the dataset into training and validation sets"""
    df = pd.read_csv(csv_path)
    
    # Shuffle the dataframe
    df_shuffled = df.sample(frac=1, random_state=random_state)
    
    # Calculate split index
    split_idx = int(len(df) * train_ratio)
    
    # Split into train and validation
    train_df = df_shuffled.iloc[:split_idx]
    val_df = df_shuffled.iloc[split_idx:]
    
    # Save to CSV
    base_path = os.path.dirname(csv_path)
    train_df.to_csv(os.path.join(base_path, 'train.csv'), index=False)
    val_df.to_csv(os.path.join(base_path, 'val.csv'), index=False)
    
    return train_df, val_df