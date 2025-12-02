from torchvision import transforms

def get_dino_transforms():
    # Roughly based on DINOv2 augmentations
    student = transforms.Compose([
        transforms.RandomResizedCrop(96, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.4, 0.4, 0.2, 0.1),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor()
    ])

    teacher = transforms.Compose([
        transforms.RandomResizedCrop(96, scale=(0.4, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ])

    return student, teacher
