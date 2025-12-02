"""
Linear Probe Evaluation for SSL Pretrained Models
Freezes backbone, trains linear classifier
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import argparse
import os
from tqdm import tqdm
import pandas as pd

class LinearProbe(nn.Module):
    def __init__(self, backbone, num_classes, feature_dim=2048):
        super().__init__()
        self.backbone = backbone
        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        self.classifier = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x):
        with torch.no_grad():
            features = self.backbone(x)
            if len(features.shape) == 4:
                features = features.mean(dim=[2, 3])
        return self.classifier(features)

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for images, labels in tqdm(dataloader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(dataloader), 100. * correct / total

def evaluate(model, dataloader, device):
    model.eval()
    correct = 0
    total = 0
    predictions = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            predictions.extend(predicted.cpu().numpy())
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return 100. * correct / total, predictions

def main():
    parser = argparse.ArgumentParser(description='Linear Probe Evaluation')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--arch', type=str, default='resnet50')
    parser.add_argument('--train-dir', type=str, required=True)
    parser.add_argument('--test-dir', type=str, required=True)
    parser.add_argument('--output', type=str, default='submission.csv')
    parser.add_argument('--num-classes', type=int, required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--num-workers', type=int, default=8)
    
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Transforms
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    train_dataset = datasets.ImageFolder(args.train_dir, transform=train_transform)
    test_dataset = datasets.ImageFolder(args.test_dir, transform=test_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                            shuffle=True, num_workers=args.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size,
                           shuffle=False, num_workers=args.num_workers)
    
    # Load pretrained model
    from models.resnet_simclr import ResNetSimCLR
    ssl_model = ResNetSimCLR(base_model=args.arch, out_dim=128)
    checkpoint = torch.load(args.checkpoint, map_location='cuda')
    ssl_model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
    
    # Feature dimension based on architecture
    feature_dims = {'resnet18': 512, 'resnet50': 2048, 'resnet101': 2048}
    feature_dim = feature_dims[args.arch]
    
    # Create linear probe model
    model = LinearProbe(ssl_model.backbone, args.num_classes, feature_dim).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.classifier.parameters(), lr=args.lr, momentum=0.9, weight_decay=0)
    
    # Training loop
    best_acc = 0
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        print(f"Epoch {epoch+1}/{args.epochs} - Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        if (epoch + 1) % 10 == 0:
            val_acc, _ = evaluate(model, test_loader, device)
            print(f"Test Acc: {val_acc:.2f}%")
            best_acc = max(best_acc, val_acc)
    
    # Final evaluation
    test_acc, predictions = evaluate(model, test_loader, device)
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    
    # Save submission
    submission = pd.DataFrame({
        'id': range(len(predictions)),
        'label': predictions
    })
    submission.to_csv(args.output, index=False)
    print(f"✅ Submission saved to {args.output}")

if __name__ == '__main__':
    main()
