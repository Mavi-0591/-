import torch
from PIL import Image
from torchvision import transforms
from config import *
from model import CRNN

def load_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    image = Image.open(image_path).convert('L')
    image = transform(image)
    image = image.unsqueeze(0)
    
    return image

def predict(image_path, model_path=None):
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, 'crnn_best.pth')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = CRNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    image = load_image(image_path).to(device)
    
    with torch.no_grad():
        output = model(image)
    
    output = output.permute(1, 0, 2)
    preds = torch.argmax(output, dim=2)
    
    text = ''
    prev_char = -1
    for c in preds[0]:
        c = c.item()
        if c != prev_char and c != 0:
            text += ALPHABET[c-1]
        prev_char = c
    
    return text

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) != 2:
        print('Usage: python inference.py <image_path>')
        sys.exit(1)
    
    image_path = sys.argv[1]
    result = predict(image_path)
    print(f'Recognized text: {result}')