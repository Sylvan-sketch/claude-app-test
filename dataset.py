import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from torchvision import transforms


class FERDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        # 1. 取出字符串并转成 48x48 的 numpy array
        pixels = self.data.iloc[idx]['pixels']
        emotion = self.data.iloc[idx]['emotion']

        img_array = np.array(pixels.split(), dtype='float32').reshape(48, 48)
        img_array = img_array / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        if self.transform:
            img_tensor = self.transform(img_array)
        else:
            img_tensor = torch.tensor(img_array, dtype=torch.float32)

        label = torch.tensor(emotion, dtype=torch.long)
        return img_tensor, label


