"""
Training loop with:
- AdamW optimizer (decoupled weight decay)
- Cosine learning rate schedule with linear warmup
- Gradient clipping
- Periodic evaluation and checkpoint saving
- Training progress with loss curves
- Resume from checkpoint with --resume flag
"""

import argparse
import math
import os
import time

import torch

from config import ModelConfig, TrainConfig
from dataset import prepare_data
from model import Transformer


def get_lr(step: int, config: TrainConfig, total_steps: int) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    if step >= total_steps:
        return config.min_lr
    progress = (step - config.warmup_steps) / (total_steps - config.warmup_steps)
    return config.min_lr + 0.5 * (config.learning_rate - config.min_lr) * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(model: Transformer, val_loader, device: str) -> float:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        n_batches += 1
        if n_batches >= 20:
            break
    model.train()
    return total_loss / max(n_batches, 1)


def save_checkpoint(model: Transformer, optimizer, step: int, loss: float, config: TrainConfig, model_config: ModelConfig):
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "loss": loss,
        "model_config": {
            "dim": model_config.dim,
            "n_layers": model_config.n_layers,
            "n_heads": model_config.n_heads,
            "n_kv_heads": model_config.n_kv_heads,
            "vocab_size": model_config.vocab_size,
            "hidden_dim": model_config.hidden_dim,
            "max_seq_len": model_config.max_seq_len,
            "dropout": model_config.dropout,
            "rope_theta": model_config.rope_theta,
            "norm_eps": model_config.norm_eps,
            "tie_embeddings": model_config.tie_embeddings,
        },
    }
    path = os.path.join(config.checkpoint_dir, f"checkpoint_{step}.pt")
    torch.save(checkpoint, path)
    best_path = os.path.join(config.checkpoint_dir, "checkpoint_best.pt")
    torch.save(checkpoint, best_path)
    print(f"  Checkpoint saved: {path}")


def train(resume: bool = False):
    train_config = TrainConfig()
    if train_config.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = train_config.device

    print("=" * 60)
    print("  FROM-SCRATCH TRANSFORMER TRAINING")
    if resume:
        print("  MODE: Resume from checkpoint")
    print("=" * 60)

    model_config = ModelConfig()

    train_loader, val_loader, tokenizer = prepare_data(
        data_dir=train_config.data_dir,
        tokenizer_path=train_config.tokenizer_path,
        vocab_size=train_config.vocab_size,
        seq_len=model_config.max_seq_len,
        batch_size=train_config.batch_size,
    )

    model_config.vocab_size = tokenizer.vocab_size
    model = Transformer(model_config).to(device)

    n_params = model.count_parameters()
    print(f"\nModel: {n_params:,} parameters ({n_params / 1e6:.1f}M)")
    print(f"  dim={model_config.dim}, layers={model_config.n_layers}, heads={model_config.n_heads}")
    print(f"  hidden_dim={model_config.hidden_dim}, vocab={model_config.vocab_size}")
    print(f"  context_length={model_config.max_seq_len}")
    print(f"  device={device}")
    print()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
        betas=(0.9, 0.95),
    )

    global_step = 0
    best_val_loss = float("inf")
    start_epoch = 0

    if resume:
        ckpt_path = os.path.join(train_config.checkpoint_dir, "checkpoint_best.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            global_step = ckpt.get("step", 0)
            best_val_loss = ckpt.get("loss", float("inf"))
            steps_per_epoch = len(train_loader)
            start_epoch = global_step // steps_per_epoch if steps_per_epoch > 0 else 0
            print(f"  Resumed from step {global_step}, loss {best_val_loss:.4f}")
        else:
            print(f"  No checkpoint found at {ckpt_path}, training from scratch")

    total_steps = train_config.max_epochs * len(train_loader)
    print(f"Training for {train_config.max_epochs} epochs ({total_steps:,} steps)")
    print(f"  batch_size={train_config.batch_size}, lr={train_config.learning_rate}")
    if resume and start_epoch > 0:
        print(f"  Resuming from epoch {start_epoch + 1}")
    print("-" * 60)

    start_time = time.time()

    for epoch in range(train_config.max_epochs):
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            lr = get_lr(global_step, train_config, total_steps)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            _, loss = model(x, y)
            loss.backward()

            if train_config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            if global_step % 10 == 0:
                elapsed = time.time() - start_time
                tokens_per_sec = (global_step + 1) * train_config.batch_size * model_config.max_seq_len / max(elapsed, 1)
                print(
                    f"  step {global_step:>6d}/{total_steps} | "
                    f"loss {loss.item():.4f} | "
                    f"lr {lr:.2e} | "
                    f"{tokens_per_sec:,.0f} tok/s"
                )

            if global_step > 0 and global_step % train_config.eval_interval == 0:
                val_loss = evaluate(model, val_loader, device)
                print(f"  >>> val_loss: {val_loss:.4f} {'(new best!)' if val_loss < best_val_loss else ''}")
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(model, optimizer, global_step, val_loss, train_config, model_config)

            elif global_step > 0 and global_step % train_config.save_interval == 0:
                save_checkpoint(model, optimizer, global_step, loss.item(), train_config, model_config)

            global_step += 1

        print(f"\n--- Epoch {epoch + 1}/{train_config.max_epochs} complete ---\n")

    val_loss = evaluate(model, val_loader, device)
    save_checkpoint(model, optimizer, global_step, val_loss, train_config, model_config)

    elapsed = time.time() - start_time
    print("=" * 60)
    print(f"  Training complete in {elapsed / 60:.1f} minutes")
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(f"  Final checkpoint: {train_config.checkpoint_dir}/checkpoint_best.pt")
    print("=" * 60)
    print("\nNext steps:")
    print("  python generate.py               # test generation")
    print("  python export_gguf.py             # export for Ollama")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train suryaLLM")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    args = parser.parse_args()
    train(resume=args.resume)
