import os
import torch
import torch.nn as nn
from config import *
from data_loader import generate_synthetic_data
from model import CRNN

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

print('Generating small dataset...')
generate_synthetic_data(TRAIN_DIR, num_samples=10)

print('Creating model...')
model = CRNN()
print(model)

print('Testing forward pass...')
input_tensor = torch.randn(1, 1, IMAGE_HEIGHT, IMAGE_WIDTH)
output = model(input_tensor)
print(f'Input shape: {input_tensor.shape}')
print(f'Output shape: {output.shape}')

print('Saving model...')
torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'crnn_demo.pth'))

print('Loading model...')
model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'crnn_demo.pth')))

print('Demo completed successfully!')