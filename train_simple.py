import os
import torch
import torch.nn as nn
from tqdm import tqdm
from config import *
from data_loader import DataGenerator, generate_synthetic_data
from model import CRNN, CTCLoss

def main():
    device = torch.device('cpu')
    print(f'Using device: {device}')
    
    print('Generating data...')
    generate_synthetic_data(TRAIN_DIR, num_samples=100)
    generate_synthetic_data(VAL_DIR, num_samples=20)
    generate_synthetic_data(TEST_DIR, num_samples=20)
    
    data_generator = DataGenerator()
    train_loader = data_generator.get_dataloader(TRAIN_DIR, batch_size=4)
    val_loader = data_generator.get_dataloader(VAL_DIR, batch_size=4)
    test_loader = data_generator.get_dataloader(TEST_DIR, batch_size=4)
    
    model = CRNN().to(device)
    criterion = CTCLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    for epoch in range(3):
        model.train()
        train_loss = 0.0
        
        for images, labels, label_indices in tqdm(train_loader, desc=f'Epoch {epoch+1}/3'):
            images = images.to(device)
            label_indices = label_indices.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(images)
            
            input_lengths = torch.full((outputs.size(1),), outputs.size(0), dtype=torch.long)
            target_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
            
            loss = criterion(outputs, label_indices, input_lengths, target_lengths)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
        
        train_loss /= len(train_loader.dataset)
        print(f'Epoch {epoch+1}/3 - Train Loss: {train_loss:.4f}')
    
    torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'crnn_best.pth'))
    
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels, _ in test_loader:
            images = images.to(device)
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
                
                total += 1
                if text == label:
                    correct += 1
    
    accuracy = correct / total
    print(f'Test Accuracy: {accuracy * 100:.2f}%')
    print(f'Correct: {correct}/{total}')

if __name__ == '__main__':
    main()