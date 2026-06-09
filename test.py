import torch
from tqdm import tqdm
from config import *
from data_loader import DataGenerator
from model import CRNN

def decode_prediction(output, alphabet=ALPHABET):
    output = output.permute(1, 0, 2)
    preds = torch.argmax(output, dim=2)
    
    decoded = []
    for pred in preds:
        text = ''
        prev_char = -1
        for c in pred:
            c = c.item()
            if c != prev_char and c != 0:
                text += alphabet[c-1]
            prev_char = c
        decoded.append(text)
    
    return decoded

def test():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    data_generator = DataGenerator()
    test_loader = data_generator.get_dataloader(TEST_DIR, batch_size=BATCH_SIZE, shuffle=False)
    
    model = CRNN().to(device)
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'crnn_best.pth'), map_location=device))
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels, _ in tqdm(test_loader, desc='Testing'):
            images = images.to(device)
            
            outputs = model(images)
            predictions = decode_prediction(outputs)
            
            for pred, label in zip(predictions, labels):
                total += 1
                if pred == label:
                    correct += 1
    
    accuracy = correct / total
    print(f'Test Accuracy: {accuracy * 100:.2f}%')
    print(f'Correct: {correct}/{total}')
    
    return accuracy

if __name__ == '__main__':
    test()