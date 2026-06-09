import torch
import torch.nn as nn

print("调试CTC训练问题")

chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
num_classes = len(chars) + 1

class DebugCRNN(nn.Module):
    def __init__(self):
        super(DebugCRNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), (1, 2)),
        )
        self.lstm = nn.LSTM(64 * 7, 32, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(64, num_classes)
    
    def forward(self, x):
        x = self.conv(x)
        b, c, h, w = x.size()
        print(f"Conv output shape: {x.shape}")
        x = x.view(b, c*h, w).permute(0, 2, 1)
        print(f"After reshape: {x.shape}")
        x, _ = self.lstm(x)
        print(f"LSTM output shape: {x.shape}")
        x = self.fc(x)
        print(f"FC output shape: {x.shape}")
        x = x.permute(1, 0, 2)
        print(f"Final output shape: {x.shape}")
        return x

model = DebugCRNN()
criterion = nn.CTCLoss(blank=0, reduction='mean')
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

print("\n测试前向传播...")
input_img = torch.randn(1, 1, 32, 100)
print(f"Input shape: {input_img.shape}")
output = model(input_img)

print("\n测试损失计算...")
target = 'ABC'
print(f"Target: '{target}'")
label_idx = torch.tensor([chars.find(c)+1 for c in target], dtype=torch.long)
print(f"Label indices: {label_idx}")

input_len = torch.tensor([output.size(0)], dtype=torch.long)
target_len = torch.tensor([len(target)], dtype=torch.long)
print(f"Input length: {input_len}, Target length: {target_len}")

loss = criterion(output, label_idx, input_len, target_len)
print(f"Loss: {loss.item()}")

print("\n测试反向传播...")
loss.backward()
print("反向传播成功!")

print("\n测试优化器更新...")
optimizer.step()
print("优化器更新成功!")

print("\n调试完成!")