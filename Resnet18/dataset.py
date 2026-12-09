import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class Dataset(Dataset):
    def __init__(self, csv_path, images_dir, transform=None):
        self.df = pd.read_csv(csv_path)
        self.images_dir = images_dir
        self.transform = transform
        self.region_to_int = {
            "Ontario" : 0,
            "British Columbia" : 1,
            "Alberta" : 2,
            "Quebec" : 3,
            "Saskatchewan" : 4,
            "Manitoba" : 5
            }


    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        img_path = os.path.join(self.images_dir, f"{row['id']}.jpg")
        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = self.region_to_int[row['region']]
        return image, label