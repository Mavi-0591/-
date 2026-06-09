import argparse
from data_loader import generate_synthetic_data
from config import TRAIN_DIR, VAL_DIR, TEST_DIR
from train import train
from test import test

def main():
    parser = argparse.ArgumentParser(description='Deep Learning Based Text Recognition System')
    parser.add_argument('--generate-data', action='store_true', help='Generate synthetic training data')
    parser.add_argument('--train', action='store_true', help='Train the model')
    parser.add_argument('--test', action='store_true', help='Test the model')
    parser.add_argument('--num-train', type=int, default=500, help='Number of training samples')
    parser.add_argument('--num-val', type=int, default=100, help='Number of validation samples')
    parser.add_argument('--num-test', type=int, default=100, help='Number of test samples')
    
    args = parser.parse_args()
    
    if args.generate_data:
        print('Generating training data...')
        generate_synthetic_data(TRAIN_DIR, num_samples=args.num_train)
        print('Generating validation data...')
        generate_synthetic_data(VAL_DIR, num_samples=args.num_val)
        print('Generating test data...')
        generate_synthetic_data(TEST_DIR, num_samples=args.num_test)
        print('Data generation complete!')
    
    if args.train:
        print('Starting training...')
        train()
    
    if args.test:
        print('Starting testing...')
        test()

if __name__ == '__main__':
    main()