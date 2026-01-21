import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import argparse
from pathlib import Path

# edge detection threshold regression network
# predicts optimal canny thresholds based on thermal image histogram
# as described in essay: 3-layer fc network with relu activations

class ThresholdPredictor(nn.Module):
    # 3 fully connected layers with relu
    # input: 256-bin histogram
    # output: 2 values (low threshold, high threshold)
    
    def __init__(self, input_size=256, hidden_size=128):
        super(ThresholdPredictor, self).__init__()
        
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, 64)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(64, 2)
        
    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        # clamp to valid range
        x = torch.clamp(x, 0, 255)
        return x


class ThermalHistogramDataset(Dataset):
    # dataset of thermal images with manually tuned optimal thresholds
    
    def __init__(self, image_dir, labels_file=None):
        self.image_dir = Path(image_dir)
        self.image_paths = list(self.image_dir.glob("*.png")) + list(self.image_dir.glob("*.jpg"))
        
        # load labels if provided, otherwise generate synthetic
        if labels_file and os.path.exists(labels_file):
            import json
            with open(labels_file, 'r') as f:
                self.labels = json.load(f)
        else:
            # generate synthetic labels for demo
            self.labels = self._generate_synthetic_labels()
    
    def _generate_synthetic_labels(self):
        # in production would use manually tuned thresholds
        labels = {}
        for img_path in self.image_paths:
            # heuristic based thresholds for demo
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                mean_val = np.mean(img)
                std_val = np.std(img)
                low = max(10, mean_val - std_val)
                high = min(250, mean_val + std_val)
                labels[img_path.name] = [low, high]
        return labels
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # load and compute histogram
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            # return zeros if image cant load
            return torch.zeros(256), torch.tensor([50.0, 150.0])
        
        hist = cv2.calcHist([img], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()
        
        # get labels
        if img_path.name in self.labels:
            thresholds = self.labels[img_path.name]
        else:
            thresholds = [50.0, 150.0]
        
        return torch.tensor(hist, dtype=torch.float32), torch.tensor(thresholds, dtype=torch.float32)


def train_threshold_network(
    data_dir,
    labels_file=None,
    epochs=80,
    batch_size=16,
    learning_rate=0.001,
    output_path='threshold_predictor.pt'
):
    print(f"\n{'='*60}")
    print("  Edge Detection Threshold Regression Training")
    print(f"{'='*60}")
    print(f"  Data Directory: {data_dir}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Learning Rate: {learning_rate}")
    print(f"{'='*60}\n")
    
    # dataset
    dataset = ThermalHistogramDataset(data_dir, labels_file)
    print(f"[+] loaded {len(dataset)} training images")
    
    # split train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ThresholdPredictor().to(device)
    
    print(f"[+] training on {device}")
    
    # loss and optimizer - using adam as mentioned in essay
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    
    # training loop
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # train
        model.train()
        train_loss = 0.0
        for histograms, thresholds in train_loader:
            histograms = histograms.to(device)
            thresholds = thresholds.to(device)
            
            optimizer.zero_grad()
            outputs = model(histograms)
            loss = criterion(outputs, thresholds)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        # validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for histograms, thresholds in val_loader:
                histograms = histograms.to(device)
                thresholds = thresholds.to(device)
                outputs = model(histograms)
                loss = criterion(outputs, thresholds)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        
        scheduler.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"  epoch {epoch+1}/{epochs} - train loss: {train_loss:.4f}, val loss: {val_loss:.4f}")
        
        # save best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_path)
    
    print(f"\n[+] training complete. best val loss: {best_val_loss:.4f}")
    print(f"[+] model saved to {output_path}")
    
    return model


def predict_thresholds(model_path, image_path):
    # predict optimal canny thresholds for a thermal image
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ThresholdPredictor().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # load image and compute histogram
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    hist = cv2.calcHist([img], [0], None, [256], [0, 256])
    hist = hist.flatten() / hist.sum()
    hist_tensor = torch.tensor(hist, dtype=torch.float32).unsqueeze(0).to(device)
    
    # predict
    with torch.no_grad():
        thresholds = model(hist_tensor)
    
    low, high = thresholds[0].cpu().numpy()
    
    print(f"[+] predicted thresholds for {image_path}:")
    print(f"    low: {low:.1f}, high: {high:.1f}")
    
    # apply and show result
    edges = cv2.Canny(img, int(low), int(high))
    
    return int(low), int(high), edges


class AdaptiveEdgeDetector:
    # wrapper for real-time use with learned threshold predictor
    
    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = ThresholdPredictor().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
    
    def detect(self, gray_image):
        # compute histogram
        hist = cv2.calcHist([gray_image], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()
        hist_tensor = torch.tensor(hist, dtype=torch.float32).unsqueeze(0).to(self.device)
        
        # predict thresholds
        with torch.no_grad():
            thresholds = self.model(hist_tensor)
        
        low, high = thresholds[0].cpu().numpy()
        
        # apply canny
        edges = cv2.Canny(gray_image, int(low), int(high))
        
        return edges, int(low), int(high)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='train edge detection threshold predictor')
    parser.add_argument('--data', type=str, default='thermal_images', help='image directory')
    parser.add_argument('--labels', type=str, default=None, help='labels json file')
    parser.add_argument('--epochs', type=int, default=80, help='training epochs')
    parser.add_argument('--batch', type=int, default=16, help='batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--output', type=str, default='threshold_predictor.pt', help='output model path')
    parser.add_argument('--test', type=str, default=None, help='test image path')
    args = parser.parse_args()
    
    if args.test:
        # test mode
        predict_thresholds(args.output, args.test)
    else:
        # train mode
        train_threshold_network(
            data_dir=args.data,
            labels_file=args.labels,
            epochs=args.epochs,
            batch_size=args.batch,
            learning_rate=args.lr,
            output_path=args.output
        )
