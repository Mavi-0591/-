import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from config import ALPHABET, IMAGE_HEIGHT, IMAGE_WIDTH

class TextDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        for filename in os.listdir(root_dir):
            if filename.endswith(('.png', '.jpg', '.jpeg')):
                self.image_paths.append(os.path.join(root_dir, filename))
                label = filename.split('_')[0]
                self.labels.append(label)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        image = Image.open(image_path).convert('L')
        
        if self.transform:
            image = self.transform(image)
        
        label_indices = [ALPHABET.find(c) + 1 for c in label]
        
        return image, label, label_indices

class DataGenerator:
    def __init__(self):
        self.transform = transforms.Compose([
            transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    
    def get_dataloader(self, root_dir, batch_size=32, shuffle=True):
        dataset = TextDataset(root_dir, transform=self.transform)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=self.collate_fn)
    
    @staticmethod
    def collate_fn(batch):
        images = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        label_indices = [item[2] for item in batch]
        
        max_label_len = max(len(indices) for indices in label_indices)
        
        padded_labels = []
        for indices in label_indices:
            padded = indices + [0] * (max_label_len - len(indices))
            padded_labels.append(padded)
        
        images = torch.stack([img for img in images])
        padded_labels = torch.tensor(padded_labels)
        
        return images, labels, padded_labels

def generate_synthetic_data(output_dir, num_samples=1000, max_length=6):
    os.makedirs(output_dir, exist_ok=True)
    
    from PIL import Image, ImageDraw, ImageFont
    import random
    
    try:
        font = ImageFont.truetype('arial.ttf', 24)
    except:
        font = ImageFont.load_default()
    
    for i in range(num_samples):
        length = random.randint(2, max_length)
        text = ''.join(random.choices(ALPHABET, k=length))
        
        image = Image.new('L', (IMAGE_WIDTH, IMAGE_HEIGHT), color=255)
        draw = ImageDraw.Draw(image)
        
        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        x = (IMAGE_WIDTH - text_width) // 2
        y = (IMAGE_HEIGHT - text_height) // 2
        
        draw.text((x, y), text, font=font, fill=0)
        
        noise = np.random.normal(0, 15, (IMAGE_HEIGHT, IMAGE_WIDTH))
        image_np = np.array(image)
        image_np = np.clip(image_np + noise, 0, 255).astype(np.uint8)
        
        image = Image.fromarray(image_np)
        
        image.save(os.path.join(output_dir, f'{text}_{i}.png'))

if __name__ == '__main__':
    from config import TRAIN_DIR, VAL_DIR, TEST_DIR
    
    print('Generating training data...')
    generate_synthetic_data(TRAIN_DIR, num_samples=500)
    
    print('Generating validation data...')
    generate_synthetic_data(VAL_DIR, num_samples=100)
    
    print('Generating test data...')
    generate_synthetic_data(TEST_DIR, num_samples=100)
    
    print('Data generation complete!')