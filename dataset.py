"""
Dataset loader: reads .txt files, trains the tokenizer, and creates training batches.

The data pipeline:
1. Read all .txt files from the data directory
2. Train a BPE tokenizer on the combined text
3. Tokenize everything into one long sequence of token IDs
4. Split into train/validation (90%/10%)
5. Serve random chunks of max_seq_len for training
"""

import os

import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import Tokenizer


def load_text_files(data_dir: str) -> str:
    texts = []
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    for filename in sorted(os.listdir(data_dir)):
        if filename.endswith(".txt"):
            filepath = os.path.join(data_dir, filename)
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                texts.append(f.read())
            print(f"  Loaded {filename} ({len(texts[-1]):,} chars)")

    if not texts:
        raise ValueError(f"No .txt files found in {data_dir}")

    combined = "\n\n".join(texts)
    print(f"  Total: {len(texts)} files, {len(combined):,} characters")
    return combined


class TextDataset(Dataset):
    def __init__(self, token_ids: torch.Tensor, seq_len: int):
        self.token_ids = token_ids
        self.seq_len = seq_len
        self.n_sequences = (len(token_ids) - 1) // seq_len

    def __len__(self) -> int:
        return self.n_sequences

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        end = start + self.seq_len
        x = self.token_ids[start:end]
        y = self.token_ids[start + 1 : end + 1]
        return x, y


def prepare_data(
    data_dir: str,
    tokenizer_path: str,
    vocab_size: int,
    seq_len: int,
    batch_size: int,
    val_split: float = 0.1,
) -> tuple[DataLoader, DataLoader, Tokenizer]:
    print("Loading text files...")
    text = load_text_files(data_dir)

    tokenizer = Tokenizer()
    if os.path.exists(tokenizer_path):
        print(f"Loading existing tokenizer from {tokenizer_path}")
        tokenizer = Tokenizer.load(tokenizer_path)
    else:
        print("Training tokenizer...")
        tokenizer.train(text, vocab_size)
        tokenizer.save(tokenizer_path)
        print(f"Tokenizer saved to {tokenizer_path}")

    print("Tokenizing text...")
    token_ids = tokenizer.encode(text)
    token_ids = torch.tensor(token_ids, dtype=torch.long)
    print(f"  {len(token_ids):,} tokens")

    min_tokens = seq_len * batch_size * 2
    if len(token_ids) < min_tokens:
        raise ValueError(
            f"Not enough data: got {len(token_ids):,} tokens, need at least {min_tokens:,}.\n"
            f"Add more .txt files to {data_dir}/ (aim for at least 1 MB of text)."
        )

    split_idx = int(len(token_ids) * (1 - val_split))
    train_ids = token_ids[:split_idx]
    val_ids = token_ids[split_idx:]

    train_dataset = TextDataset(train_ids, seq_len)
    val_dataset = TextDataset(val_ids, seq_len)

    print(f"  Train: {len(train_dataset):,} sequences")
    print(f"  Val:   {len(val_dataset):,} sequences")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)

    return train_loader, val_loader, tokenizer
