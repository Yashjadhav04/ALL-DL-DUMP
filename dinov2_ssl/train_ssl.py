import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from utils.augmentations import get_dino_transforms
from utils.data import SSLImageDataset
from models.resnet_backbone import ResNet18Backbone
from models.dino_v2_head import DINOv2ProjectionHead
from models.ssl_losses import DINOLoss


def train_dino(
    data_dir="/scratch/yj3076/dinov2_ssl/data/pretrain",
    batch_size=128,
    num_workers=8,
    epochs=20,
    lr=1e-3,
    out_dir="/scratch/yj3076/dinov2_ssl/checkpoints"
):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 🔹 Dataset
    transform_student, transform_teacher = get_dino_transforms()
    dataset = SSLImageDataset(data_dir, transform_student, transform_teacher)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)

    # 🔹 Model
    backbone = ResNet18Backbone().to(device)
    head_student = DINOv2ProjectionHead().to(device)
    head_teacher = DINOv2ProjectionHead().to(device)

    # Teacher weights not updated by grads
    for p in head_teacher.parameters():
        p.requires_grad = False

    criterion = DINOLoss()
    optimizer = optim.Adam(list(backbone.parameters()) + list(head_student.parameters()), lr=lr)

    os.makedirs(out_dir, exist_ok=True)

    # 🔹 Training Loop
    for epoch in range(epochs):
        for i, (img_s, img_t) in enumerate(loader):
            img_s, img_t = img_s.to(device), img_t.to(device)

            # forward student
            feat_s = backbone(img_s)
            proj_s = head_student(feat_s)

            # forward teacher
            with torch.no_grad():
                feat_t = backbone(img_t)
                proj_t = head_teacher(feat_t)

            loss = criterion(proj_s, proj_t)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # EMA update for teacher
            with torch.no_grad():
                m = 0.996
                for param_s, param_t in zip(head_student.parameters(), head_teacher.parameters()):
                    param_t.data = m * param_t.data + (1 - m) * param_s.data

            if i % 100 == 0:
                print(f"Epoch {epoch} Step {i}: Loss {loss.item():.4f}")

        # Save checkpoint
        ckpt_path = f"{out_dir}/epoch_{epoch}.pt"
        torch.save(backbone.state_dict(), ckpt_path)
        print(f"Saved: {ckpt_path}")


if __name__ == "__main__":
    train_dino()
