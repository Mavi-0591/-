import os
import torch
import torch.nn as nn
from tqdm import tqdm

class CRNN(nn.Module):
    def __init__(self):
        super(CRNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.Conv2d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), (1, 2)),
            
            nn.Conv2d(128, 256, 2),
            nn.ReLU()
        )
        self.lstm1 = nn.LSTM(256 * 6, 128, bidirectional=True, batch_first=True)
        self.lstm2 = nn.LSTM(256, 128, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(256, 63)
    
    def forward(self, x):
        x = self.conv(x)
        b, c, h, w = x.size()
        x = x.view(b, c*h, w).permute(0, 2, 1)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = self.fc(x)
        return x.permute(1, 0, 2)

def generate_data(output_dir, num_samples, chars):
    from PIL import Image, ImageDraw, ImageFont
    import random
    import numpy as np
    
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        font = ImageFont.truetype('arial.ttf', 24)
    except:
        font = ImageFont.load_default()
    
    for i in range(num_samples):
        length = random.randint(3, 6)
        text = ''.join(random.choices(chars, k=length))
        
        img = Image.new('L', (100, 32), 255)
        draw = ImageDraw.Draw(img)
        
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
        x, y = (100-tw)//2, (32-th)//2
        
        draw.text((x, y), text, font=font, fill=0)
        
        noise = np.random.normal(0, 10, (32, 100))
        img_np = np.array(img)
        img_np = np.clip(img_np + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(img_np)
        
        img.save(f'{output_dir}/{text}_{i}.png')

def main():
    chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    
    print("="*60)
    print("基于深度学习的文字识别系统 - 改进版训练")
    print("="*60)
    
    print("\n【阶段1】生成数据集")
    print("-"*60)
    train_size, val_size, test_size = 200, 50, 50
    generate_data('data/train', train_size, chars)
    generate_data('data/val', val_size, chars)
    generate_data('data/test', test_size, chars)
    print(f"训练集: {train_size} | 验证集: {val_size} | 测试集: {test_size}")
    
    print("\n【阶段2】数据加载")
    print("-"*60)
    from torchvision import transforms
    from PIL import Image
    from torch.utils.data import Dataset, DataLoader
    
    class TextDataset(Dataset):
        def __init__(self, root, transform):
            self.root = root
            self.transform = transform
            self.files = [f for f in os.listdir(root) if f.endswith('.png')]
        
        def __len__(self):
            return len(self.files)
        
        def __getitem__(self, idx):
            f = self.files[idx]
            img = Image.open(f'{self.root}/{f}').convert('L')
            label = f.split('_')[0]
            return self.transform(img), label
    
    transform = transforms.Compose([
        transforms.Resize((32, 100)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    train_ds = TextDataset('data/train', transform)
    val_ds = TextDataset('data/val', transform)
    test_ds = TextDataset('data/test', transform)
    
    def collate_fn(batch):
        imgs = torch.stack([item[0] for item in batch])
        labels = [item[1] for item in batch]
        label_idx = []
        max_len = max(len(l) for l in labels)
        for l in labels:
            idx = [chars.find(c)+1 for c in l]
            idx += [0] * (max_len - len(idx))
            label_idx.append(idx)
        return imgs, labels, torch.tensor(label_idx)
    
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=8, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=8, collate_fn=collate_fn)
    
    print(f"训练批次: {len(train_loader)} | 验证批次: {len(val_loader)}")
    
    print("\n【阶段3】模型初始化")
    print("-"*60)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CRNN().to(device)
    criterion = nn.CTCLoss(blank=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    
    print(f"设备: {device}")
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\n【阶段4】训练开始")
    print("-"*60)
    best_val_loss = float('inf')
    
    for epoch in range(20):
        model.train()
        train_loss = 0
        
        for imgs, labels, label_idx in tqdm(train_loader, desc=f'Epoch {epoch+1}/20'):
            imgs, label_idx = imgs.to(device), label_idx.to(device)
            optimizer.zero_grad()
            
            output = model(imgs)
            input_len = torch.full((output.size(1),), output.size(0), dtype=torch.long)
            target_len = torch.tensor([len(l) for l in labels], dtype=torch.long)
            
            loss = criterion(output, label_idx, input_len, target_len)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * imgs.size(0)
        
        train_loss /= len(train_loader.dataset)
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for imgs, labels, label_idx in val_loader:
                imgs, label_idx = imgs.to(device), label_idx.to(device)
                output = model(imgs)
                input_len = torch.full((output.size(1),), output.size(0), dtype=torch.long)
                target_len = torch.tensor([len(l) for l in labels], dtype=torch.long)
                loss = criterion(output, label_idx, input_len, target_len)
                val_loss += loss.item() * imgs.size(0)
        
        val_loss /= len(val_loader.dataset)
        scheduler.step()
        
        print(f"训练损失: {train_loss:.4f} | 验证损失: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'models/crnn_best.pth')
            print("模型已保存!")
        
        print("-"*60)
    
    print("\n【阶段5】测试评估")
    print("-"*60)
    model.load_state_dict(torch.load('models/crnn_best.pth'))
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for imgs, labels, _ in test_loader:
            imgs = imgs.to(device)
            output = model(imgs)
            output = output.permute(1, 0, 2)
            preds = torch.argmax(output, dim=2)
            
            for pred, label in zip(preds, labels):
                text = ''
                prev = -1
                for c in pred:
                    c = c.item()
                    if c != prev and c != 0 and c <= len(chars):
                        text += chars[c-1]
                    prev = c
                
                total += 1
                if text == label:
                    correct += 1
                print(f"标签: {label:6s} | 预测: {text:6s} {'✓' if text == label else '✗'}")
    
    acc = correct / total * 100
    print(f"\n测试准确率: {acc:.2f}% ({correct}/{total})")
    print("="*60)
    print("训练完成!")
    print("="*60)

if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    main()