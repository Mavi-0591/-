import torch
import torch.nn as nn

print("简单训练测试")

class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.fc = nn.Linear(10, 3)
    
    def forward(self, x):
        return self.fc(x)

model = SimpleModel()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

print("\n训练开始...")
for epoch in range(10):
    optimizer.zero_grad()
    
    x = torch.randn(1, 10)
    y = torch.tensor([1])
    
    output = model(x)
    loss = criterion(output, y)
    loss.backward()
    optimizer.step()
    
    pred = torch.argmax(output)
    acc = 1 if pred == y else 0
    print(f"Epoch {epoch+1} | Loss: {loss.item():.4f} | 预测: {pred.item()} | 正确: {acc}")

print("\n测试完成!")