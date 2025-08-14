import torch
import torch.nn as nn
import torchvision.models as models

class ImageFeatureExtractor(nn.Module):
    def __init__(self, backbone='resnet50'):
        super(ImageFeatureExtractor, self).__init__()
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=True)
            # Remove the final classification layer
            self.features = nn.Sequential(*list(self.backbone.children())[:-1])
            self.output_dim = 2048
        elif backbone == 'densenet121':
            self.backbone = models.densenet121(pretrained=True)
            self.features = self.backbone.features
            self.output_dim = 1024
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
            
    def forward(self, x):
        x = self.features(x)
        # Flatten the output for the fusion module
        return torch.flatten(x, start_dim=1)

class TabularFeatureExtractor(nn.Module):
    def __init__(self, input_dim, output_dim=256):
        super(TabularFeatureExtractor, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, output_dim),
            nn.ReLU(),
            nn.BatchNorm1d(output_dim)
        )
        
    def forward(self, x):
        return self.model(x)

class FusionModule(nn.Module):
    def __init__(self, image_dim, tabular_dim, output_dim=512):
        super(FusionModule, self).__init__()
        self.combined_dim = image_dim + tabular_dim
        
        self.fusion = nn.Sequential(
            nn.Linear(self.combined_dim, output_dim),
            nn.ReLU(),
            nn.BatchNorm1d(output_dim),
            nn.Dropout(0.3)
        )
        
    def forward(self, image_features, tabular_features):
        # Concatenate features along the feature dimension
        combined = torch.cat((image_features, tabular_features), dim=1)
        return self.fusion(combined)

class MultimodalCancerModel(nn.Module):
    def __init__(self, tabular_dim, num_classes=5, dropout_rate=0.3, backbone='resnet50'):
        """
        Multimodal cancer diagnosis model combining X-ray images and EHR data
        
        Args:
            tabular_dim: Dimension of tabular features
            num_classes: Number of cancer types to classify
            dropout_rate: Dropout rate for regularization
            backbone: Backbone CNN model for image feature extraction
        """
        super(MultimodalCancerModel, self).__init__()
        
        # Image feature extraction
        self.image_extractor = ImageFeatureExtractor(backbone=backbone)
        image_feature_dim = self.image_extractor.output_dim
        
        # Tabular feature extraction
        self.tabular_extractor = TabularFeatureExtractor(
            input_dim=tabular_dim, 
            output_dim=256
        )
        tabular_feature_dim = 256
        
        # Feature fusion
        self.fusion = FusionModule(
            image_dim=image_feature_dim,
            tabular_dim=tabular_feature_dim,
            output_dim=512
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, images, tabular):
        """
        Forward pass through the model
        
        Args:
            images: Batch of images
            tabular: Batch of tabular features
            
        Returns:
            logits: Classification logits
        """
        # Extract features
        image_features = self.image_extractor(images)
        tabular_features = self.tabular_extractor(tabular)
        
        # Fuse features
        fused_features = self.fusion(image_features, tabular_features)
        
        # Classification
        logits = self.classifier(fused_features)
        
        return logits