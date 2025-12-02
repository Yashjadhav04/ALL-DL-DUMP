import os
from PIL import Image
from torch.utils.data import Dataset

class SSLImageDataset(Dataset):
    def __init__(self, root, transform_student, transform_teacher):
        self.root = root
        self.paths = []
        for fname in os.listdir(root):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                self.paths.append(os.path.join(root, fname))

        self.ts = transform_student
        self.tt = transform_teacher

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.ts(img), self.tt(img)
