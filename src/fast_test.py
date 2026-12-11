#!/usr/bin/env python
"""
Fast test using small synthetic data to verify pipeline works
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
import numpy as np

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

# Generate synthetic data (simulating text classification)
np.random.seed(42)
torch.manual_seed(42)

VOCAB_SIZE = 5000
SEQ_LEN = 100
NUM_CLASSES = 2
N_TRAIN = 2000
N_TEST = 500

# Create synthetic sequences
X_train = torch.randint(1, VOCAB_SIZE, (N_TRAIN, SEQ_LEN))
y_train = torch.randint(0, NUM_CLASSES, (N_TRAIN,))
X_test = torch.randint(1, VOCAB_SIZE, (N_TEST, SEQ_LEN))
y_test = torch.randint(0, NUM_CLASSES, (N_TEST,))

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=32, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=32, shuffle=False)

# Simple CNN (Kim's architecture)
class TextCNN(nn.Module):
    def __init__(self, vocab_size, emb_dim=64, num_filters=64, filter_sizes=[3,4,5], num_classes=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (fs, emb_dim)) for fs in filter_sizes
        ])
        self.fc = nn.Linear(len(filter_sizes) * num_filters, num_classes)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.embedding(x).unsqueeze(1)  # [batch, 1, seq_len, emb_dim]
        conved = [torch.relu(conv(x)).squeeze(3) for conv in self.convs]
        pooled = [torch.max(c, dim=2)[0] for c in conved]
        cat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(cat)

# Optimizers
OPTIMIZERS = {
    'SGD': lambda p: optim.SGD(p, lr=0.01),
    'Adam': lambda p: optim.Adam(p, lr=0.001),
    'RMSprop': lambda p: optim.RMSprop(p, lr=0.001),
    'Adagrad': lambda p: optim.Adagrad(p, lr=0.01),
    'Adadelta': lambda p: optim.Adadelta(p, lr=1.0),
    'Adamax': lambda p: optim.Adamax(p, lr=0.001),
    'NAdam': lambda p: optim.NAdam(p, lr=0.001),
}

criterion = nn.CrossEntropyLoss()

def train(model, loader, opt, criterion):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        opt.step()
        total_loss += loss.item()
        _, pred = out.max(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return total_loss / len(loader), 100 * correct / total

def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item()
            _, pred = out.max(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return total_loss / len(loader), 100 * correct / total

print("="*60)
print("FAST OPTIMIZER COMPARISON (Synthetic Data)")
print("="*60)

results = {}
for name, opt_fn in OPTIMIZERS.items():
    print(f"\n--- {name} ---")
    model = TextCNN(VOCAB_SIZE).to(DEVICE)
    opt = opt_fn(model.parameters())
    
    for epoch in range(5):
        tr_loss, tr_acc = train(model, train_loader, opt, criterion)
        te_loss, te_acc = evaluate(model, test_loader, criterion)
        print(f"  Epoch {epoch+1}: Train={tr_acc:.2f}%, Test={te_acc:.2f}%")
    
    results[name] = te_acc

print("\n" + "="*60)
print("RESULTS")
print("="*60)
for name, acc in sorted(results.items(), key=lambda x: -x[1]):
    print(f"  {name}: {acc:.2f}%")