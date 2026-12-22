from dataclasses import dataclass


@dataclass
class ModelConfig:
    dim: int = 288
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 6
    vocab_size: int = -1
    hidden_dim: int = 768
    max_seq_len: int = 256
    dropout: float = 0.0
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    tie_embeddings: bool = True


@dataclass
class TrainConfig:
    batch_size: int = 32
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    max_epochs: int = 10
    eval_interval: int = 100
    save_interval: int = 1000
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    device: str = "cpu"
    checkpoint_dir: str = "checkpoints"
    data_dir: str = "data"
    tokenizer_path: str = "checkpoints/tokenizer.json"
    vocab_size: int = 4096
