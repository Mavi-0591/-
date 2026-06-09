import os
import torch
import torch.nn as nn

class SimpleCRNN(nn.Module):
    def __init__(self):
        super(SimpleCRNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.lstm = nn.LSTM(16*8, 32, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(64, 63)
    
    def forward(self, x):
        x = self.conv(x)
        b, c, h, w = x.size()
        x = x.view(b, c*h, w).permute(0, 2, 1)
        x, _ = self.lstm(x)
        x = self.fc(x)
        return x.permute(1, 0, 2)

def generate_sample_data():
    from PIL import Image, ImageDraw, ImageFont
    import random
    
    chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'
    os.makedirs('data/train', exist_ok=True)
    os.makedirs('data/test', exist_ok=True)
    
    font = ImageFont.load_default()
    
    for i in range(10):
        text = ''.join(random.choices(chars, k=4))
        img = Image.new('L', (100, 32), 255)
        draw = ImageDraw.Draw(img)
        draw.text((10, 8), text, font=font, fill=0)
        img.save(f'data/train/{text}_{i}.png')
    
    for i in range(3):
        text = ''.join(random.choices(chars, k=4))
        img = Image.new('L', (100, 32), 255)
        draw = ImageDraw.Draw(img)
        draw.text((10, 8), text, font=font, fill=0)
        img.save(f'data/test/{text}_{i}.png')
    
    return chars

def main():
    print("="*60)
    print("基于深度学习的文字识别系统 - 训练演示")
    print("="*60)
    
    print("\n【阶段1】生成数据")
    print("-"*60)
    chars = generate_sample_data()
    print("训练集: 10样本 | 测试集: 3样本")
    
    print("\n【阶段2】加载数据")
    print("-"*60)
    from torchvision import transforms
    from PIL import Image
    
    transform = transforms.Compose([
        transforms.Resize((32, 100)),
        transforms.ToTensor(),
    ])
    
    train_images = []
    train_labels = []
    
    for f in os.listdir('data/train'):
        if f.endswith('.png'):
            img = Image.open(f'data/train/{f}').convert('L')
            train_images.append(transform(img))
            train_labels.append(f.split('_')[0])
    
    print(f"加载完成: {len(train_images)} 张图像")
    
    print("\n【阶段3】模型初始化")
    print("-"*60)
    model = SimpleCRNN()
    criterion = nn.CTCLoss(blank=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\n【阶段4】训练开始")
    print("-"*60)
    
    for epoch in range(2):
        model.train()
        epoch_loss = 0
        
        for i, (img, label) in enumerate(zip(train_images, train_labels)):
            img = img.unsqueeze(0)
            optimizer.zero_grad()
            
            output = model(img)
            
            input_len = torch.tensor([output.size(0)], dtype=torch.long)
            label_idx = torch.tensor([chars.find(c)+1 for c in label], dtype=torch.long)
            target_len = torch.tensor([len(label)], dtype=torch.long)
            
            loss = criterion(output, label_idx, input_len, target_len)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            print(f"Epoch {epoch+1}/2 | Batch {i+1}/{len(train_images)} | Loss: {loss.item():.4f}")
        
        avg_loss = epoch_loss / len(train_images)
        print(f">>> Epoch {epoch+1}/2 平均损失: {avg_loss:.4f}")
        print("-"*60)
    
    print("\n【阶段5】测试评估")
    print("-"*60)
    model.eval()
    
    correct = 0
    total = 0
    
    for f in os.listdir('data/test'):
        if f.endswith('.png'):
            img = Image.open(f'data/test/{f}').convert('L')
            img = transform(img).unsqueeze(0)
            label = f.split('_')[0]
            
            with torch.no_grad():
                output = model(img)
            
            output = output.permute(1, 0, 2)
            pred = torch.argmax(output, dim=2)[0]
            
            text = ''
            prev = -1
            for c in pred:
                c = c.item()
                if c != prev and c != 0 and c <= len(chars):
                    text += chars[c-1]
                prev = c
            
            result = '✓' if text == label else '✗'
            print(f"标签: {label} | 预测: {text} {result}")
            total += 1
            if text == label:
                correct += 1
    
    print(f"\n测试准确率: {correct/total*100:.2f}% ({correct}/{total})")
    print("="*60)
    print("训练演示完成!")
    print("="*60)

if __name__ == '__main__':
    main()