from dataclasses import dataclass


@dataclass
class ModelConfig:
    dim: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 8
    vocab_size: int = -1
    hidden_dim: int = 1376
    max_seq_len: int = 512
    dropout: float = 0.1
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True


@dataclass
class TrainConfig:
    batch_size: int = 32
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    max_epochs: int = 10
    eval_interval: int = 500
    save_interval: int = 2000
    warmup_steps: int = 300
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    device: str = "auto"
    checkpoint_dir: str = "checkpoints"
    data_dir: str = "data"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    vocab_size: int = 8192
