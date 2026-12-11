#!/usr/bin/env python
"""
Quick test script to verify the pipeline works
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from collections import Counter
from tqdm import tqdm
import time

from reproduce import basic_english_tokenize, load_imdb_data

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

# Quick test with small subset
print("Loading IMDB (small subset)...")
texts, labels, test_texts, test_labels = load_imdb_data(max_samples=2000)

print(f"Train: {len(texts)}, Test: {len(test_texts)}")

# Build vocab
counter = Counter()
for text in texts:
    counter.update(basic_english_tokenize(text))

vocab = {'<pad>': 0, '<unk>': 1}
for i, (word, _) in enumerate(counter.most_common(5000)):
    vocab[word] = i + 2

print(f"Vocab size: {len(vocab)}")

# Simple dataset
class SimpleDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len=100):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        tokens = basic_english_tokenize(self.texts[idx])[:self.max_len]
        indices = [self.vocab.get(t, 1) for t in tokens]
        if len(indices) < self.max_len:
            indices += [0] * (self.max_len - len(indices))
        return torch.tensor(indices), torch.tensor(self.labels[idx])

# Simple CNN
class SimpleCNN(nn.Module):
    def __init__(self, vocab_size, emb_dim=64, num_filters=64, filter_size=5, max_len=100):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(emb_dim, num_filters, filter_size, padding=filter_size//2)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Linear(num_filters, 2)
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = self.embedding(x).permute(0, 2, 1)
        x = self.pool(torch.relu(self.conv(x))).squeeze(-1)
        x = self.dropout(x)
        return self.fc(x)

# Test all optimizers
optimizers = {
    'SGD': lambda p: optim.SGD(p, lr=0.01),
    'Adam': lambda p: optim.Adam(p, lr=0.001),
    'RMSprop': lambda p: optim.RMSprop(p, lr=0.001),
    'Adagrad': lambda p: optim.Adagrad(p, lr=0.01),
    'Adadelta': lambda p: optim.Adadelta(p, lr=1.0),
    'Adamax': lambda p: optim.Adamax(p, lr=0.001),
    'NAdam': lambda p: optim.NAdam(p, lr=0.001),
}

train_ds = SimpleDataset(texts, labels, vocab, max_len=100)
test_ds = SimpleDataset(test_texts, test_labels, vocab, max_len=100)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)

criterion = nn.CrossEntropyLoss()
results = {}

for name, opt_fn in optimizers.items():
    print(f"\n--- {name} ---")
    model = SimpleCNN(len(vocab)).to(DEVICE)
    opt = opt_fn(model.parameters())
    
    # Train 3 epochs
    for epoch in range(3):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
    
    # Evaluate
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            _, pred = out.max(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    
    acc = 100 * correct / total
    results[name] = acc
    print(f"  Test Accuracy: {acc:.2f}%")

print("\n=== RESULTS ===")
for name, acc in sorted(results.items(), key=lambda x: -x[1]):
    print(f"  {name}: {acc:.2f}%")