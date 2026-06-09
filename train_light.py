import os
import torch
import torch.nn as nn

from config import *
from data_loader import DataGenerator, generate_synthetic_data

class SimpleCRNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super(SimpleCRNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(3, 3), padding=(1, 1)),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=(3, 3), padding=(1, 1)),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1)),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), (1, 2)),
        )
        self.lstm = nn.LSTM(64 * 7, 64, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(128, num_classes)
    
    def forward(self, x):
        x = self.conv(x)
        batch, channels, height, width = x.size()
        x = x.view(batch, channels * height, width).permute(0, 2, 1)
        x, _ = self.lstm(x)
        x = self.fc(x)
        return x.permute(1, 0, 2)

def main():
    print("="*60)
    print("基于深度学习的文字识别系统 - 训练演示")
    print("="*60)
    
    print("\n【阶段1】数据准备")
    print("-"*60)
    generate_synthetic_data(TRAIN_DIR, num_samples=20)
    generate_synthetic_data(VAL_DIR, num_samples=5)
    generate_synthetic_data(TEST_DIR, num_samples=5)
    print("训练集: 20样本 | 验证集: 5样本 | 测试集: 5样本")
    
    print("\n【阶段2】模型初始化")
    print("-"*60)
    model = SimpleCRNN()
    criterion = nn.CTCLoss(blank=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    
    data_gen = DataGenerator()
    train_loader = data_gen.get_dataloader(TRAIN_DIR, batch_size=2)
    
    print("\n【阶段3】训练开始")
    print("-"*60)
    
    for epoch in range(2):
        model.train()
        total_loss = 0
        
        for batch_idx, (images, labels, label_indices) in enumerate(train_loader):
            optimizer.zero_grad()
            
            outputs = model(images)
            input_len = torch.full((outputs.size(1),), outputs.size(0), dtype=torch.long)
            target_len = torch.tensor([len(l) for l in labels], dtype=torch.long)
            
            loss = criterion(outputs, label_indices, input_len, target_len)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            print(f"Epoch {epoch+1}/2 | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}/2 | 平均损失: {avg_loss:.4f}")
        print("-"*60)
    
    print("\n【阶段4】模型保存")
    print("-"*60)
    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'crnn_light.pth'))
    print("模型已保存: models/crnn_light.pth")
    
    print("\n【阶段5】测试评估")
    print("-"*60)
    model.eval()
    test_loader = data_gen.get_dataloader(TEST_DIR, batch_size=1)
    
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels, _ in test_loader:
            outputs = model(images)
            outputs = outputs.permute(1, 0, 2)
            preds = torch.argmax(outputs, dim=2)
            
            for pred, label in zip(preds, labels):
                text = ''
                prev_char = -1
                for c in pred:
                    c = c.item()
                    if c != prev_char and c != 0:
                        text += ALPHABET[c-1]
                    prev_char = c
                
                print(f"标签: {label} | 预测: {text} {'✓' if text == label else '✗'}")
                total += 1
                if text == label:
                    correct += 1
    
    print(f"\n测试准确率: {correct/total*100:.2f}% ({correct}/{total})")
    print("="*60)
    print("训练演示完成!")
    print("="*60)

if __name__ == '__main__':
    main()