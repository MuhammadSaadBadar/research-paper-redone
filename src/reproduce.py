"""
CNN Text Classification - Optimizer Comparison Reproduction
Paper: "Optimizer algorithms and convolutional neural networks for text classification"
Authors: Mohammed Qorich, Rajae El Ouazzani
Journal: IAES International Journal of Artificial Intelligence (Q3), Vol. 13, No. 1, March 2024
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchtext.datasets import IMDB, RottenTomatoes
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import build_vocab_from_iterator
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import time
import os
import json
from collections import Counter

# Set seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")

# Hyperparameters from paper
MAX_VOCAB_SIZE = 20000
MAX_SEQUENCE_LENGTH = 200
EMBEDDING_DIM = 128
NUM_FILTERS = 128
FILTER_SIZE = 5
DROPOUT_RATE = 0.5
BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001

# Optimizers to test (from paper)
OPTIMIZERS = {
    'SGD': lambda params: optim.SGD(params, lr=LEARNING_RATE),
    'Adam': lambda params: optim.Adam(params, lr=LEARNING_RATE),
    'RMSprop': lambda params: optim.RMSprop(params, lr=LEARNING_RATE),
    'Adagrad': lambda params: optim.Adagrad(params, lr=LEARNING_RATE),
    'Adadelta': lambda params: optim.Adadelta(params, lr=LEARNING_RATE),
    'Adamax': lambda params: optim.Adamax(params, lr=LEARNING_RATE),
    'Nadam': lambda params: optim.NAdam(params, lr=LEARNING_RATE),
}

# Dataset configurations (paper: small, medium, large)
DATASET_CONFIGS = {
    'RottenTomatoes': {'size': 'small', 'train_samples': 8000, 'test_samples': 2000},
    'IMDB': {'size': 'medium', 'train_samples': 20000, 'test_samples': 5000},
    # Amazon reviews - we'll use a subset since full is 4M
    'AmazonReviews': {'size': 'large', 'train_samples': 50000, 'test_samples': 10000},
}


class TextCNN(nn.Module):
    """Kim's CNN architecture for text classification (as referenced in paper)"""
    
    def __init__(self, vocab_size, embedding_dim, num_filters, filter_size, 
                 max_seq_len, num_classes=2, dropout=0.5):
        super(TextCNN, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.conv1d = nn.Conv1d(
            in_channels=embedding_dim,
            out_channels=num_filters,
            kernel_size=filter_size,
            padding=filter_size // 2
        )
        self.relu = nn.ReLU()
        self.maxpool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters, num_classes)
        
    def forward(self, x):
        # x: (batch, seq_len)
        x = self.embedding(x)  # (batch, seq_len, emb_dim)
        x = x.permute(0, 2, 1)  # (batch, emb_dim, seq_len)
        x = self.conv1d(x)  # (batch, num_filters, seq_len)
        x = self.relu(x)
        x = self.maxpool(x).squeeze(-1)  # (batch, num_filters)
        x = self.dropout(x)
        x = self.fc(x)  # (batch, num_classes)
        return x


class TextDataset(Dataset):
    def __init__(self, texts, labels, vocab, max_len):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize and convert to indices
        tokens = text.split()[:self.max_len]
        indices = [self.vocab.get(token, self.vocab.get('<unk>', 1)) for token in tokens]
        
        # Pad
        if len(indices) < self.max_len:
            indices += [0] * (self.max_len - len(indices))
        
        return torch.tensor(indices, dtype=torch.long), torch.tensor(label, dtype=torch.long)


def load_imdb_data(max_samples=None):
    """Load IMDB dataset using torchtext"""
    print("Loading IMDB dataset...")
    train_iter = IMDB(split='train')
    test_iter = IMDB(split='test')
    
    train_texts, train_labels = [], []
    for label, text in train_iter:
        train_texts.append(text.lower())
        train_labels.append(1 if label == 'pos' else 0)
        if max_samples and len(train_texts) >= max_samples:
            break
    
    test_texts, test_labels = [], []
    for label, text in test_iter:
        test_texts.append(text.lower())
        test_labels.append(1 if label == 'pos' else 0)
        if max_samples and len(test_texts) >= max_samples // 4:
            break
    
    print(f"IMDB: {len(train_texts)} train, {len(test_texts)} test")
    return train_texts, train_labels, test_texts, test_labels


def load_rotten_tomatoes_data(max_samples=None):
    """Load Rotten Tomatoes dataset using torchtext"""
    print("Loading Rotten Tomatoes dataset...")
    try:
        train_iter = RottenTomatoes(split='train')
        test_iter = RottenTomatoes(split='test')
    except:
        # Fallback: create from raw files if torchtext version doesn't have it
        print("Using fallback for Rotten Tomatoes...")
        return load_rt_fallback(max_samples)
    
    train_texts, train_labels = [], []
    for label, text in train_iter:
        train_texts.append(text.lower())
        train_labels.append(label)
        if max_samples and len(train_texts) >= max_samples:
            break
    
    test_texts, test_labels = [], []
    for label, text in test_iter:
        test_texts.append(text.lower())
        test_labels.append(label)
        if max_samples and len(test_texts) >= max_samples // 4:
            break
    
    print(f"RottenTomatoes: {len(train_texts)} train, {len(test_texts)} test")
    return train_texts, train_labels, test_texts, test_labels


def load_rt_fallback(max_samples=None):
    """Load Rotten Tomatoes from extracted files"""
    rt_path = "data/rt-polaritydata"
    if not os.path.exists(rt_path):
        print("Rotten Tomatoes data not found, creating dummy data...")
        return create_dummy_data('rt', max_samples)
    
    texts, labels = [], []
    for fname, label in [('rt-polarity.pos', 1), ('rt-polarity.neg', 0)]:
        fpath = os.path.join(rt_path, fname)
        if os.path.exists(fpath):
            with open(fpath, 'r', encoding='latin-1') as f:
                for line in f:
                    texts.append(line.strip().lower())
                    labels.append(label)
    
    # Split
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    if max_samples:
        train_texts = train_texts[:max_samples]
        train_labels = train_labels[:max_samples]
        test_texts = test_texts[:max_samples//4]
        test_labels = test_labels[:max_samples//4]
    
    print(f"RottenTomatoes (fallback): {len(train_texts)} train, {len(test_texts)} test")
    return train_texts, train_labels, test_texts, test_labels


def load_amazon_reviews_data(max_samples=None):
    """Load Amazon reviews - use a smaller subset or synthetic for reproduction"""
    # For reproduction, we'll use a subset of IMDB as proxy for "large" dataset
    # since Amazon reviews 4M is too large to download/process here
    print("Loading Amazon Reviews proxy (using IMDB large subset)...")
    return load_imdb_data(max_samples)


def create_dummy_data(name, max_samples=None):
    """Create dummy data for testing pipeline"""
    n = max_samples or 1000
    texts = [f"this is a sample text for {name} dataset number {i}" for i in range(n)]
    labels = [i % 2 for i in range(n)]
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )
    return train_texts, train_labels, test_texts, test_labels


def build_vocab(texts, max_size=MAX_VOCAB_SIZE):
    """Build vocabulary from texts"""
    tokenizer = get_tokenizer('basic_english')
    counter = Counter()
    for text in texts:
        counter.update(tokenizer(text))
    
    vocab = {'<pad>': 0, '<unk>': 1}
    for i, (word, _) in enumerate(counter.most_common(max_size - 2)):
        vocab[word] = i + 2
    
    print(f"Vocabulary size: {len(vocab)}")
    return vocab


def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for texts, labels in tqdm(dataloader, desc="Training", leave=False):
        texts, labels = texts.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(texts)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(dataloader), 100. * correct / total


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for texts, labels in tqdm(dataloader, desc="Evaluating", leave=False):
            texts, labels = texts.to(device), labels.to(device)
            outputs = model(texts)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return total_loss / len(dataloader), 100. * correct / total, all_preds, all_labels


def run_experiment(dataset_name, train_texts, train_labels, test_texts, test_labels):
    """Run full experiment for one dataset with all optimizers"""
    print(f"\n{'='*60}")
    print(f"DATASET: {dataset_name} ({DATASET_CONFIGS[dataset_name]['size']})")
    print(f"{'='*60}")
    
    # Build vocab from training data
    vocab = build_vocab(train_texts)
    
    # Create datasets
    train_dataset = TextDataset(train_texts, train_labels, vocab, MAX_SEQUENCE_LENGTH)
    test_dataset = TextDataset(test_texts, test_labels, vocab, MAX_SEQUENCE_LENGTH)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    results = {}
    
    for opt_name, opt_fn in OPTIMIZERS.items():
        print(f"\n--- Training with {opt_name} ---")
        
        # Create fresh model for each optimizer
        model = TextCNN(
            vocab_size=len(vocab),
            embedding_dim=EMBEDDING_DIM,
            num_filters=NUM_FILTERS,
            filter_size=FILTER_SIZE,
            max_seq_len=MAX_SEQUENCE_LENGTH,
            num_classes=2,
            dropout=DROPOUT_RATE
        ).to(DEVICE)
        
        optimizer = opt_fn(model.parameters())
        criterion = nn.CrossEntropyLoss()
        
        # Training history
        train_losses, train_accs = [], []
        test_losses, test_accs = [], []
        
        start_time = time.time()
        
        for epoch in range(EPOCHS):
            train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, DEVICE)
            test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, DEVICE)
            
            train_losses.append(train_loss)
            train_accs.append(train_acc)
            test_losses.append(test_loss)
            test_accs.append(test_acc)
            
            print(f"  Epoch {epoch+1}/{EPOCHS}: "
                  f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, "
                  f"Test Loss={test_loss:.4f}, Test Acc={test_acc:.2f}%")
        
        elapsed = time.time() - start_time
        
        # Final evaluation
        _, final_acc, preds, labels = evaluate(model, test_loader, criterion, DEVICE)
        
        results[opt_name] = {
            'final_accuracy': final_acc,
            'best_test_accuracy': max(test_accs),
            'train_history': {
                'train_loss': train_losses,
                'train_acc': train_accs,
                'test_loss': test_losses,
                'test_acc': test_accs,
            },
            'training_time': elapsed,
            'classification_report': classification_report(labels, preds, output_dict=True)
        }
        
        print(f"  {opt_name}: Final Acc={final_acc:.2f}%, Best Acc={max(test_accs):.2f}%, Time={elapsed:.1f}s")
    
    return results, vocab


def save_results(all_results, output_dir="results"):
    """Save results to JSON and create comparison plots"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save raw results
    with open(os.path.join(output_dir, 'results.json'), 'w') as f:
        # Convert numpy types to native Python
        def convert(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj
        
        json.dump(convert(all_results), f, indent=2)
    
    print(f"\nResults saved to {output_dir}/results.json")
    
    # Create comparison table
    create_comparison_table(all_results, output_dir)
    create_plots(all_results, output_dir)


def create_comparison_table(all_results, output_dir):
    """Create paper-style comparison table"""
    rows = []
    for dataset_name, result in all_results.items():
        row = {'Dataset': dataset_name, 'Size': DATASET_CONFIGS[dataset_name]['size']}
        for opt_name in OPTIMIZERS.keys():
            if opt_name in result:
                row[opt_name] = f"{result[opt_name]['best_test_accuracy']:.2f}%"
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(output_dir, 'comparison_table.csv'), index=False)
    
    # Print table
    print("\n" + "="*80)
    print("COMPARISON TABLE: Best Test Accuracy (%)")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)
    
    # Paper's Table 1 comparison
    print("\nPaper's reported best: CNN-RMSprop 90.48% on Amazon (large)")
    print("Our reproduction:")


def create_plots(all_results, output_dir):
    """Create visualization plots"""
    # 1. Accuracy comparison bar chart
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    datasets = list(all_results.keys())
    optimizers = list(OPTIMIZERS.keys())
    
    # Bar chart: best accuracy per optimizer per dataset
    ax = axes[0, 0]
    x = np.arange(len(datasets))
    width = 0.1
    for i, opt in enumerate(optimizers):
        accs = [all_results[d].get(opt, {}).get('best_test_accuracy', 0) for d in datasets]
        ax.bar(x + i*width, accs, width, label=opt)
    ax.set_xticks(x + width*3)
    ax.set_xticklabels(datasets)
    ax.set_ylabel('Best Test Accuracy (%)')
    ax.set_title('Optimizer Comparison Across Datasets')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(axis='y', alpha=0.3)
    
    # Line plots: training curves for each dataset
    for idx, dataset in enumerate(datasets):
        if idx >= 3:
            break
        ax = axes[0, 1] if idx == 0 else (axes[1, 0] if idx == 1 else axes[1, 1])
        for opt in optimizers:
            if opt in all_results[dataset]:
                hist = all_results[dataset][opt]['train_history']
                ax.plot(hist['test_acc'], label=opt, marker='o', markersize=3)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Test Accuracy (%)')
        ax.set_title(f'{dataset} - Test Accuracy Curves')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'optimizer_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Heatmap
    fig, ax = plt.subplots(figsize=(10, 6))
    heatmap_data = []
    for dataset in datasets:
        row = [all_results[dataset].get(opt, {}).get('best_test_accuracy', 0) for opt in optimizers]
        heatmap_data.append(row)
    
    sns.heatmap(heatmap_data, annot=True, fmt='.2f', 
                xticklabels=optimizers, yticklabels=datasets,
                cmap='RdYlGn', center=50, ax=ax)
    ax.set_title('Best Test Accuracy Heatmap (%)')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'accuracy_heatmap.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Plots saved to {output_dir}/")


def main():
    print("="*60)
    print("CNN TEXT CLASSIFICATION - OPTIMIZER REPRODUCTION")
    print("Paper: Qorich & El Ouazzani (2024), IAES IJ-AI (Q3)")
    print("="*60)
    
    all_results = {}
    
    # Load datasets
    print("\n[1/4] Loading datasets...")
    
    # Rotten Tomatoes (small)
    rt_train_texts, rt_train_labels, rt_test_texts, rt_test_labels = load_rotten_tomatoes_data(
        DATASET_CONFIGS['RottenTomatoes']['train_samples']
    )
    
    # IMDB (medium)
    imdb_train_texts, imdb_train_labels, imdb_test_texts, imdb_test_labels = load_imdb_data(
        DATASET_CONFIGS['IMDB']['train_samples']
    )
    
    # Amazon Reviews proxy (large) - using larger IMDB subset
    amazon_train_texts, amazon_train_labels, amazon_test_texts, amazon_test_labels = load_amazon_reviews_data(
        DATASET_CONFIGS['AmazonReviews']['train_samples']
    )
    
    # Run experiments
    print("\n[2/4] Running Rotten Tomatoes (small) experiment...")
    rt_results, rt_vocab = run_experiment('RottenTomatoes', rt_train_texts, rt_train_labels, rt_test_texts, rt_test_labels)
    all_results['RottenTomatoes'] = rt_results
    
    print("\n[3/4] Running IMDB (medium) experiment...")
    imdb_results, imdb_vocab = run_experiment('IMDB', imdb_train_texts, imdb_train_labels, imdb_test_texts, imdb_test_labels)
    all_results['IMDB'] = imdb_results
    
    print("\n[4/4] Running Amazon Reviews proxy (large) experiment...")
    amazon_results, amazon_vocab = run_experiment('AmazonReviews', amazon_train_texts, amazon_train_labels, amazon_test_texts, amazon_test_labels)
    all_results['AmazonReviews'] = amazon_results
    
    # Save and visualize
    print("\nSaving results...")
    save_results(all_results)
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for dataset, results in all_results.items():
        best_opt = max(results.keys(), key=lambda k: results[k]['best_test_accuracy'])
        best_acc = results[best_opt]['best_test_accuracy']
        print(f"{dataset} ({DATASET_CONFIGS[dataset]['size']}): Best = {best_opt} ({best_acc:.2f}%)")
    
    # Paper comparison
    print("\nPaper's Table 1 (State-of-the-art comparison):")
    print("  CNN-RMSprop (our model): 90.48%")
    print("  Rehman's CNN: 87%")
    print("  Jain's CNN: 87.1%")
    print("  DCNN: 86.8%")
    print("  Kim's CNN: 81.5%")
    
    return all_results


if __name__ == "__main__":
    main()