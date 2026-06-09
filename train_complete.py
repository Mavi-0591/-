import os
import torch
import torch.nn as nn
import random

class CRNN(nn.Module):
    def __init__(self, num_classes=37):
        super(CRNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), (1, 2)),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), (1, 2)),
        )
        
        self.lstm = nn.LSTM(256 * 2, 128, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(256, num_classes)
    
    def forward(self, x):
        x = self.conv(x)
        batch, channels, height, width = x.size()
        x = x.view(batch, channels * height, width)
        x = x.permute(0, 2, 1)
        
        x, _ = self.lstm(x)
        x = self.fc(x)
        
        return x.permute(1, 0, 2)

def generate_data(output_dir, num_samples, chars):
    from PIL import Image, ImageDraw, ImageFont
    os.makedirs(output_dir, exist_ok=True)
    font = ImageFont.load_default()
    
    for i in range(num_samples):
        length = random.randint(2, 4)
        text = ''.join(random.choices(chars, k=length))
        img = Image.new('L', (100, 32), 255)
        draw = ImageDraw.Draw(img)
        draw.text((10, 8), text, font=font, fill=0)
        img.save(f'{output_dir}/{text}_{i}.png')

def main():
    chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    num_classes = len(chars) + 1
    
    print("="*60)
    print("基于深度学习的文字识别系统 - 完整训练")
    print("="*60)
    
    print("\n【阶段1】生成数据集")
    print("-"*60)
    import shutil
    if os.path.exists('data'):
        shutil.rmtree('data')
    
    train_size, test_size = 2000, 200
    generate_data('data/train', train_size, chars)
    generate_data('data/test', test_size, chars)
    print(f"训练集: {train_size} | 测试集: {test_size}")
    
    print("\n【阶段2】数据加载")
    print("-"*60)
    from torchvision import transforms
    from PIL import Image
    
    transform = transforms.Compose([
        transforms.Resize((32, 100)),
        transforms.ToTensor(),
    ])
    
    train_data = []
    for f in os.listdir('data/train'):
        if f.endswith('.png'):
            img = Image.open(f'data/train/{f}').convert('L')
            label = f.split('_')[0]
            if all(c in chars for c in label):
                train_data.append((transform(img), label))
    
    test_data = []
    for f in os.listdir('data/test'):
        if f.endswith('.png'):
            img = Image.open(f'data/test/{f}').convert('L')
            label = f.split('_')[0]
            if all(c in chars for c in label):
                test_data.append((transform(img), label))
    
    print(f"训练数据: {len(train_data)} | 测试数据: {len(test_data)}")
    
    print("\n【阶段3】模型初始化")
    print("-"*60)
    model = CRNN(num_classes=num_classes)
    criterion = nn.CTCLoss(blank=0, reduction='mean')
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")
    
    print("\n【阶段4】训练开始")
    print("-"*60)
    best_acc = 0
    
    for epoch in range(100):
        model.train()
        total_loss = 0
        random.shuffle(train_data)
        
        for img, label in train_data[:500]:
            img = img.unsqueeze(0)
            optimizer.zero_grad()
            
            output = model(img)
            
            input_len = torch.tensor([output.size(0)], dtype=torch.long)
            label_idx = torch.tensor([chars.find(c)+1 for c in label], dtype=torch.long)
            target_len = torch.tensor([len(label)], dtype=torch.long)
            
            loss = criterion(output, label_idx, input_len, target_len)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / min(500, len(train_data))
        
        if (epoch + 1) % 10 == 0:
            model.eval()
            correct = 0
            total = 0
            
            with torch.no_grad():
                for img, label in test_data[:50]:
                    img = img.unsqueeze(0)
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
                    
                    total += 1
                    if text == label:
                        correct += 1
            
            acc = correct / total * 100
            if acc > best_acc:
                best_acc = acc
            
            print(f"Epoch {epoch+1}/100 | 损失: {avg_loss:.4f} | 测试准确率: {acc:.2f}% | 最佳: {best_acc:.2f}%")
    
    print("\n【阶段5】最终测试")
    print("-"*60)
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for img, label in test_data:
            img = img.unsqueeze(0)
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
            print(f"标签: {label:6s} | 预测: {text:6s} {result}")
            total += 1
            if text == label:
                correct += 1
    
    acc = correct / total * 100
    print(f"\n最终测试准确率: {acc:.2f}% ({correct}/{total})")
    print("="*60)
    print("训练完成!")
    print("="*60)

if __name__ == '__main__':
    os.makedirs('models', exist_ok=True)
    main()