from torch import nn
import torch
from torchvision.transforms import v2

class BatchedAugment2D(nn.Module):
    def __init__(self, image_size=224, use_hflip=False):
        super().__init__()
        self.image_size = image_size

        hflip = v2.RandomHorizontalFlip(p=0.5) if use_hflip else v2.Identity()

        self.train_tf = v2.Compose([
            v2.ToDtype(torch.float32, scale=True), 
            v2.RandomResizedCrop(image_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
            v2.RandomApply([v2.RandomRotation(degrees=7)], p=0.6),
            v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.2))], p=0.25),
            v2.RandomApply([v2.ColorJitter(brightness=0.15, contrast=0.15)], p=0.6),
            v2.RandomApply([v2.GaussianNoise(sigma=0.02)], p=0.25),
            hflip,
            v2.Resize((image_size, image_size)),
        ])

        self.eval_tf = v2.Compose([
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize((image_size, image_size)),
        ])

    def forward(self, batch, mode="train"):
        if mode.lower() == "train":
            return self.train_tf(batch)
        return self.eval_tf(batch)

