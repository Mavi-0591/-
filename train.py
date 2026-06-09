import os
import torch
import torch.nn as nn
from tqdm import tqdm
from config import *
from data_loader import DataGenerator
from model import CRNN, CTCLoss

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    data_generator = DataGenerator()
    train_loader = data_generator.get_dataloader(TRAIN_DIR, batch_size=BATCH_SIZE)
    val_loader = data_generator.get_dataloader(VAL_DIR, batch_size=BATCH_SIZE)
    
    model = CRNN().to(device)
    criterion = CTCLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for images, labels, label_indices in tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS}'):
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
        
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for images, labels, label_indices in val_loader:
                images = images.to(device)
                label_indices = label_indices.to(device)
                
                outputs = model(images)
                
                input_lengths = torch.full((outputs.size(1),), outputs.size(0), dtype=torch.long)
                target_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
                
                loss = criterion(outputs, label_indices, input_lengths, target_lengths)
                val_loss += loss.item() * images.size(0)
        
        val_loss /= len(val_loader.dataset)
        
        print(f'Epoch {epoch+1}/{EPOCHS} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, 'crnn_best.pth'))
            print('Saved best model')
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOP_PATIENCE:
                print('Early stopping triggered')
                break
        
        if (epoch + 1) % SAVE_EVERY_EPOCH == 0:
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, f'crnn_epoch_{epoch+1}.pth'))
    
    print('Training complete!')

if __name__ == '__main__':
    train()