import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

torch.manual_seed(42)
np.random.seed(42)

def create_challenge_dataset(num_samples=10000, seq_len=64):
    print(f"Generating hard dataset (N={num_samples}, L={seq_len})...")
    X = torch.zeros(num_samples, seq_len)
    Y = torch.zeros(num_samples, dtype=torch.long)
    
    t = torch.linspace(0, 4*math.pi, seq_len)
    
    for i in range(num_samples):
        phase = torch.rand(1) * 2 * math.pi
        noise = torch.randn(seq_len) * 0.1
        is_fast = torch.rand(1) > 0.5
        is_sharp = torch.rand(1) > 0.5
        freq = 2.0 if is_fast else 1.0
        base_wave = torch.sin(freq * t + phase)
        
        if is_sharp:
            wave = torch.sign(base_wave)
        else:
            wave = base_wave

        if not is_fast and not is_sharp:
            Y[i] = 0
        elif is_fast and is_sharp:
            Y[i] = 1
        elif not is_fast and is_sharp:
            Y[i] = 2
        else: # is_fast and not is_sharp
            Y[i] = 3
            
        X[i] = wave + noise

    X = X - X.mean(dim=1, keepdim=True)
    X = X / (X.std(dim=1, keepdim=True) + 1e-5)
        
    return TensorDataset(X, Y)

class PolynomialLogisticRegression(nn.Module):
    def __init__(self, input_dim, num_classes, degree=2):
        super().__init__()
        self.degree = degree
        self.input_dim = input_dim
        
        dim1 = input_dim
        dim2 = (input_dim * (input_dim + 1)) // 2 if degree >= 2 else 0
        
        total_dim = dim1 + dim2
        print(f"PLR-{degree}Order Input Dim: {input_dim} | Expanded Feature Dim: {total_dim}")
        
        self.linear = nn.Linear(total_dim, num_classes)

    def forward(self, x):
        B, D = x.shape
        features = [x]
        
        if self.degree >= 2:
            x_outer = torch.bmm(x.unsqueeze(2), x.unsqueeze(1))
            rows, cols = torch.triu_indices(D, D)
            poly_feats = x_outer[:, rows, cols]
            features.append(poly_feats)
            
        x_all = torch.cat(features, dim=1)
        return self.linear(x_all)

class LearnablePQLUT(nn.Module):
    def __init__(self, input_dim, num_classes, num_blocks=4, lut_size=256):
        super().__init__()
        self.num_blocks = num_blocks
        self.block_dim = input_dim // num_blocks
        self.lut_size = lut_size
        self.num_classes = num_classes
        
        self.projectors = nn.ModuleList([
            nn.Linear(self.block_dim, lut_size) for _ in range(num_blocks)
        ])
        
        self.luts = nn.Parameter(torch.randn(num_blocks, lut_size, num_classes) * 0.01)
        self.bias = nn.Parameter(torch.zeros(num_classes))
        self.temperature = 1.0

    def forward(self, x, training=False):
        B = x.shape[0]
        x = x.view(B, self.num_blocks, self.block_dim)
        out = torch.zeros(B, self.num_classes, device=x.device)
        
        for i, proj in enumerate(self.projectors):
            logits = proj(x[:, i, :])
            
            if training:
                probs = F.gumbel_softmax(logits, tau=self.temperature, hard=True)
                val = probs @ self.luts[i]
            else:
                indices = torch.argmax(logits, dim=1)
                val = self.luts[i][indices] # [B, C]
                
            out += val
            
        return out + self.bias

def train(model, train_loader, epochs=20, lr=0.01, is_lut=False):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    model.train()
    
    losses = []
    for epoch in range(epochs):
        total_loss = 0
        if is_lut:
            model.temperature = max(0.5, 2.0 * (0.9 ** epoch))
            
        for x, y in train_loader:
            optimizer.zero_grad()
            if is_lut:
                out = model(x, training=True)
            else:
                out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        losses.append(total_loss / len(train_loader))
        if (epoch+1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {losses[-1]:.4f}")
    return losses

def evaluate(model, test_loader, is_lut=False):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            if is_lut:
                out = model(x, training=False)
            else:
                out = model(x)
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def benchmark_latency(model, input_shape, is_lut=False, runs=1000):
    model.eval()
    x = torch.randn(1, *input_shape) # Batch size 1
    
    # Warmup
    for _ in range(100):
        if is_lut: model(x, training=False)
        else: model(x)
        
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(runs):
            if is_lut: model(x, training=False)
            else: model(x)
    end = time.perf_counter()
    return (end - start) / runs * 1e6 # microseconds

if __name__ == "__main__":
    SEQ_LEN = 512
    NUM_CLASSES = 4
    BATCH_SIZE = 128
    EPOCHS = 30
    
    dataset = create_challenge_dataset(10000, SEQ_LEN)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_ds, test_ds = torch.utils.data.random_split(dataset, [train_size, test_size])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)
    
    print("\n" + "="*40)
    print("      Model Comparison Experiment      ")
    print("="*40)

    print("\n[1] Training Linear Regression (PLR-1)...")
    model_lr = PolynomialLogisticRegression(SEQ_LEN, NUM_CLASSES, degree=1)
    train(model_lr, train_loader, EPOCHS)
    acc_lr = evaluate(model_lr, test_loader)
    
    print("\n[2] Training Polynomial LR (Degree 2)...")
    model_plr = PolynomialLogisticRegression(SEQ_LEN, NUM_CLASSES, degree=2)
    train(model_plr, train_loader, EPOCHS)
    acc_plr = evaluate(model_plr, test_loader)

    print("\n[3] Training Learnable PQ-LUT...")
    model_lut = LearnablePQLUT(SEQ_LEN, NUM_CLASSES, num_blocks=4, lut_size=256) 
    train(model_lut, train_loader, EPOCHS, is_lut=True)
    acc_lut = evaluate(model_lut, test_loader, is_lut=True)
    
    print("\n" + "="*40)
    print("            Final Results              ")
    print("="*40)
    
    params_lr = count_parameters(model_lr)
    params_plr = count_parameters(model_plr)
    params_lut = count_parameters(model_lut)
    
    lat_lr = benchmark_latency(model_lr, (SEQ_LEN,))
    lat_plr = benchmark_latency(model_plr, (SEQ_LEN,))
    lat_lut = benchmark_latency(model_lut, (SEQ_LEN,), is_lut=True)
    
    print(f"{'Model':<20} | {'Accuracy':<10} | {'Params':<10} | {'Latency (us)':<15}")
    print("-" * 65)
    print(f"{'Linear LR':<20} | {acc_lr*100:.2f}%     | {params_lr:<10} | {lat_lr:.2f}")
    print(f"{'Poly LR (Deg=2)':<20} | {acc_plr*100:.2f}%     | {params_plr:<10} | {lat_plr:.2f}")
    print(f"{'Learnable LUT':<20} | {acc_lut*100:.2f}%     | {params_lut:<10} | {lat_lut:.2f}")
    
    print("-" * 65)