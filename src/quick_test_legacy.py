#!/usr/bin/env python
"""
Quick test using torchtext legacy API (v0.6.0)
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchtext.legacy import data
from torchtext.legacy.datasets import IMDB
from torchtext.legacy.data import Field, LabelField, TabularDataset
from torchtext.vocab import GloVe
from tqdm import tqdm
import random

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

# Fix seeds
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True

# Define fields
TEXT = Field(tokenize='spacy', tokenizer_language='en_core_web_sm', 
             lower=True, include_lengths=True, batch_first=True)
LABEL = LabelField(dtype=torch.float)

print("Loading IMDB dataset...")
train_data, test_data = IMDB.splits(TEXT, LABEL)

# Use small subset for quick test
train_data, _ = train_data.split(split_ratio=0.1, random_state=random.seed(SEED))
test_data, _ = test_data.split(split_ratio=0.1, random_state=random.seed(SEED))

print(f"Train examples: {len(train_data)}")
print(f"Test examples: {len(test_data)}")

# Build vocab
MAX_VOCAB_SIZE = 10000
TEXT.build_vocab(train_data, max_size=MAX_VOCAB_SIZE, vectors=GloVe(name='6B', dim=100))
LABEL.build_vocab(train_data)

print(f"Vocab size: {len(TEXT.vocab)}")

# Create iterators
BATCH_SIZE = 32
train_iterator, test_iterator = data.BucketIterator.splits(
    (train_data, test_data),
    batch_size=BATCH_SIZE,
    device=DEVICE,
    sort_key=lambda x: len(x.text),
    sort_within_batch=True
)

# Simple CNN model
class SimpleCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_filters, filter_sizes, output_dim, 
                 dropout, pad_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.convs = nn.ModuleList([
            nn.Conv2d(1, num_filters, (fs, embedding_dim)) for fs in filter_sizes
        ])
        self.fc = nn.Linear(len(filter_sizes) * num_filters, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, text, text_lengths):
        # text = [batch size, sent len]
        embedded = self.embedding(text)  # [batch size, sent len, emb dim]
        embedded = embedded.unsqueeze(1)  # [batch size, 1, sent len, emb dim]
        
        conved = [torch.relu(conv(embedded)).squeeze(3) for conv in self.convs]
        pooled = [torch.max(conv, dim=2)[0] for conv in conved]
        
        cat = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(cat)

# Model parameters
INPUT_DIM = len(TEXT.vocab)
EMBEDDING_DIM = 100
NUM_FILTERS = 100
FILTER_SIZES = [3, 4, 5]
OUTPUT_DIM = 1
DROPOUT = 0.5
PAD_IDX = TEXT.vocab.stoi[TEXT.pad_token]

model = SimpleCNN(INPUT_DIM, EMBEDDING_DIM, NUM_FILTERS, FILTER_SIZES, 
                  OUTPUT_DIM, DROPOUT, PAD_IDX).to(DEVICE)

# Load pretrained embeddings
pretrained_embeddings = TEXT.vocab.vectors
model.embedding.weight.data.copy_(pretrained_embeddings)
model.embedding.weight.data[PAD_IDX] = torch.zeros(EMBEDDING_DIM)

# Optimizers to test
OPTIMIZERS = {
    'SGD': lambda params: optim.SGD(params, lr=0.001),
    'Adam': lambda params: optim.Adam(params, lr=0.001),
    'RMSprop': lambda params: optim.RMSprop(params, lr=0.001),
    'Adagrad': lambda params: optim.Adagrad(params, lr=0.001),
    'Adadelta': lambda params: optim.Adadelta(params, lr=1.0),
    'Adamax': lambda params: optim.Adamax(params, lr=0.001),
    'NAdam': lambda params: optim.NAdam(params, lr=0.001),
}

criterion = nn.BCEWithLogitsLoss().to(DEVICE)

def binary_accuracy(preds, y):
    rounded_preds = torch.round(torch.sigmoid(preds))
    correct = (rounded_preds == y).float()
    return correct.sum() / len(correct)

def train(model, iterator, optimizer, criterion):
    epoch_loss = 0
    epoch_acc = 0
    model.train()
    
    for batch in tqdm(iterator, desc="Training", leave=False):
        optimizer.zero_grad()
        predictions = model(batch.text[0], batch.text[1]).squeeze(1)
        loss = criterion(predictions, batch.label)
        acc = binary_accuracy(predictions, batch.label)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
        epoch_acc += acc.item()
    
    return epoch_loss / len(iterator), epoch_acc / len(iterator)

def evaluate(model, iterator, criterion):
    epoch_loss = 0
    epoch_acc = 0
    model.eval()
    
    with torch.no_grad():
        for batch in tqdm(iterator, desc="Evaluating", leave=False):
            predictions = model(batch.text[0], batch.text[1]).squeeze(1)
            loss = criterion(predictions, batch.label)
            acc = binary_accuracy(predictions, batch.label)
            epoch_loss += loss.item()
            epoch_acc += acc.item()
    
    return epoch_loss / len(iterator), epoch_acc / len(iterator)

print("\n" + "="*60)
print("TESTING ALL OPTIMIZERS (3 epochs each)")
print("="*60)

results = {}
for opt_name, opt_fn in OPTIMIZERS.items():
    print(f"\n--- {opt_name} ---")
    
    # Fresh model for each optimizer
    model = SimpleCNN(INPUT_DIM, EMBEDDING_DIM, NUM_FILTERS, FILTER_SIZES, 
                      OUTPUT_DIM, DROPOUT, PAD_IDX).to(DEVICE)
    model.embedding.weight.data.copy_(pretrained_embeddings)
    model.embedding.weight.data[PAD_IDX] = torch.zeros(EMBEDDING_DIM)
    
    optimizer = opt_fn(model.parameters())
    
    for epoch in range(3):
        train_loss, train_acc = train(model, train_iterator, optimizer, criterion)
        test_loss, test_acc = evaluate(model, test_iterator, criterion)
        print(f"  Epoch {epoch+1}: Train Loss={train_loss:.4f}, Train Acc={train_acc*100:.2f}%, "
              f"Test Loss={test_loss:.4f}, Test Acc={test_acc*100:.2f}%")
    
    results[opt_name] = test_acc * 100

print("\n" + "="*60)
print("FINAL RESULTS (Test Accuracy %)")
print("="*60)
for name, acc in sorted(results.items(), key=lambda x: -x[1]):
    print(f"  {name}: {acc:.2f}%")

# Paper comparison
print("\nPaper's findings:")
print("  Best for small/medium: Adam")
print("  Best for large: RMSprop (90.48%)")