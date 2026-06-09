import torch
import torch.nn as nn
from config import NUM_CLASSES, IMAGE_HEIGHT, IMAGE_WIDTH

class CRNN(nn.Module):
    def __init__(self, img_h=IMAGE_HEIGHT, num_classes=NUM_CLASSES):
        super(CRNN, self).__init__()
        
        self.img_h = img_h
        
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            
            nn.Conv2d(32, 64, kernel_size=(3, 3), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2)),
            
            nn.Conv2d(64, 128, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(128, 128, kernel_size=(3, 3), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(1, 2)),
            
            nn.Conv2d(128, 256, kernel_size=(2, 2)),
            nn.ReLU(inplace=True)
        )
        
        self.lstm1 = nn.LSTM(256 * 6, 128, bidirectional=True, batch_first=True)
        self.lstm2 = nn.LSTM(256, 128, bidirectional=True, batch_first=True)
        
        self.fc = nn.Linear(256, num_classes)
    
    def forward(self, x):
        x = self.conv(x)
        batch, channels, height, width = x.size()
        x = x.view(batch, channels * height, width)
        x = x.permute(0, 2, 1)
        
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = self.fc(x)
        
        x = x.permute(1, 0, 2)
        return x

class CTCLoss(nn.Module):
    def __init__(self):
        super(CTCLoss, self).__init__()
        self.criterion = nn.CTCLoss(blank=0, reduction='mean')
    
    def forward(self, logits, targets, input_lengths, target_lengths):
        return self.criterion(logits, targets, input_lengths, target_lengths)

if __name__ == '__main__':
    model = CRNN()
    print(model)
    
    input_tensor = torch.randn(1, 1, IMAGE_HEIGHT, IMAGE_WIDTH)
    output = model(input_tensor)
    print(f'Input shape: {input_tensor.shape}')
    print(f'Output shape: {output.shape}')