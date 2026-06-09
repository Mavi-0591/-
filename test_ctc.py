import torch
import torch.nn as nn

print("测试CTC损失和模型")

chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
num_classes = len(chars) + 1

class TestModel(nn.Module):
    def __init__(self):
        super(TestModel, self).__init__()
        self.fc = nn.Linear(100, num_classes)
    
    def forward(self, x):
        batch, seq_len, _ = x.size()
        x = x.reshape(-1, 100)
        x = self.fc(x)
        x = x.reshape(batch, seq_len, num_classes)
        return x.permute(1, 0, 2)

model = TestModel()
criterion = nn.CTCLoss(blank=0, reduction='mean')
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

print("\n开始简单训练测试...")
for epoch in range(10):
    model.train()
    optimizer.zero_grad()
    
    input_seq = torch.randn(1, 11, 100)
    output = model(input_seq)
    
    target = 'ABC'
    target_idx = torch.tensor([chars.find(c)+1 for c in target], dtype=torch.long)
    
    input_len = torch.tensor([output.size(0)], dtype=torch.long)
    target_len = torch.tensor([len(target)], dtype=torch.long)
    
    loss = criterion(output, target_idx, input_len, target_len)
    loss.backward()
    optimizer.step()
    
    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f}")

print("\n测试预测...")
model.eval()
with torch.no_grad():
    output = model(torch.randn(1, 11, 100))
    output = output.permute(1, 0, 2)
    pred = torch.argmax(output, dim=2)[0]
    
    text = ''
    prev = -1
    for c in pred:
        c = c.item()
        if c != prev and c != 0 and c <= len(chars):
            text += chars[c-1]
        prev = c
    
    print(f"预测结果: '{text}'")
    print("测试完成!")