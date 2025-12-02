"""
KNN Evaluation for SSL Pretrained Models
Loads checkpoint, extracts features, runs KNN on test data
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize
import numpy as np
import argparse
import os
from tqdm import tqdm
import pandas as pd

def load_pretrained_model(checkpoint_path, arch='resnet50'):
    """Load SSL pretrained model"""
    from models.resnet_simclr import ResNetSimCLR
    
    model = ResNetSimCLR(base_model=arch, out_dim=128)
    checkpoint = torch.load(checkpoint_path, map_location='cuda')
    
    # Load state dict
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    model.load_state_dict(state_dict)
    model = model.backbone  # Extract backbone only
    model.eval()
    return model

def extract_features(model, dataloader, device):
    """Extract features from pretrained model"""
    features = []
    labels = []
    
    model.eval()
    with torch.no_grad():
        for images, lbls in tqdm(dataloader, desc="Extracting features"):
            images = images.to(device)
            feats = model(images)
            
            # Global average pooling if needed
            if len(feats.shape) == 4:
                feats = feats.mean(dim=[2, 3])
            
            features.append(feats.cpu().numpy())
            labels.append(lbls.numpy())
    
    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)
    
    # L2 normalize features
    features = normalize(features, axis=1)
    
    return features, labels

def main():
    parser = argparse.ArgumentParser(description='KNN Evaluation')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--arch', type=str, default='resnet50', help='Model architecture')
    parser.add_argument('--train-dir', type=str, required=True, help='Training data directory')
    parser.add_argument('--test-dir', type=str, required=True, help='Test data directory')
    parser.add_argument('--output', type=str, default='submission.csv', help='Output CSV file')
    parser.add_argument('--k', type=int, default=20, help='Number of neighbors')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size')
    parser.add_argument('--num-workers', type=int, default=8, help='Number of workers')
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data transforms (minimal augmentation for evaluation)
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    print("Loading datasets...")
    train_dataset = datasets.ImageFolder(args.train_dir, transform=transform)
    test_dataset = datasets.ImageFolder(args.test_dir, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                            shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                           shuffle=False, num_workers=args.num_workers)
    
    # Load model
    print(f"Loading checkpoint: {args.checkpoint}")
    model = load_pretrained_model(args.checkpoint, args.arch).to(device)
    
    # Extract features
    print("Extracting training features...")
    train_features, train_labels = extract_features(model, train_loader, device)
    
    print("Extracting test features...")
    test_features, test_labels = extract_features(model, test_loader, device)
    
    # Train KNN
    print(f"Training KNN with k={args.k}...")
    knn = KNeighborsClassifier(n_neighbors=args.k, metric='cosine', n_jobs=-1)
    knn.fit(train_features, train_labels)
    
    # Predict
    print("Making predictions...")
    predictions = knn.predict(test_features)
    
    # Calculate accuracy
    accuracy = (predictions == test_labels).mean()
    print(f"KNN Accuracy: {accuracy * 100:.2f}%")
    
    # Generate submission file
    print(f"Saving submission to {args.output}...")
    submission = pd.DataFrame({
        'id': range(len(predictions)),
        'label': predictions
    })
    submission.to_csv(args.output, index=False)
    print(f"✅ Submission saved!")
    
    return accuracy

if __name__ == '__main__':
    main()
