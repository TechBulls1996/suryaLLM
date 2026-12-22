# suryaLLM

A from-scratch LLM built in PyTorch for learning purposes. Implements a LLaMA-style decoder-only transformer that trains on CPU and exports to GGUF format for running via Ollama.

## Architecture

- **Model**: LLaMA-style decoder-only transformer (~7.2M parameters)
- **Tokenizer**: Byte Pair Encoding (BPE) built from scratch
- **Features**: RMSNorm, Rotary Position Embeddings (RoPE), SwiGLU activation, Grouped Query Attention
- **Config**: dim=288, 6 layers, 6 heads, vocab=4096, context=256 tokens

## Project Structure

```
├── config.py           # Model & training hyperparameters
├── tokenizer.py        # BPE tokenizer (train + encode/decode)
├── model.py            # Transformer architecture (RMSNorm, RoPE, Attention, FFN)
├── dataset.py          # Data loading, tokenization, train/val split
├── train.py            # Training loop (AdamW, cosine LR, gradient clipping)
├── generate.py         # Interactive text generation (top-k, top-p sampling)
├── export_gguf.py      # Export trained model to GGUF format
├── create_dataset.py   # Script to generate Q&A + GK training data
├── create_ncert_ssc.py # NCERT Class 1-12 + SSC GK India dataset
├── chat.py             # Interactive chat with feedback loop + auto-retrain
├── run_all.py          # Single command to run full pipeline
├── Modelfile           # Ollama model configuration
├── data/               # Training text files (.txt) + corrections
└── checkpoints/        # Saved model checkpoints & tokenizer
```

## Setup

### 1. Install dependencies

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy tqdm gguf
```

Or use:
```bash
pip install -r requirements.txt
```

### 2. Prepare training data

Add `.txt` files to the `data/` folder. The model trains on all `.txt` files in that directory.

To generate the included Q&A + general knowledge dataset:
```bash
python create_dataset.py
```

You can also add your own text files alongside it.

### 3. Train the model

```bash
python train.py
```

This will:
1. Train a BPE tokenizer on your data
2. Tokenize the text and create train/val splits
3. Train the transformer for the configured number of epochs
4. Save checkpoints to `checkpoints/`

Training takes ~25-50 minutes on CPU depending on data size and epochs.

Key training config (edit in `config.py`):
- `max_epochs`: Number of training epochs (default: 50)
- `batch_size`: Batch size (default: 32)
- `learning_rate`: Peak learning rate (default: 3e-4)
- `seq_len`: Context window length (default: 256)

### 4. Test generation

Interactive mode:
```bash
python generate.py
```

With a prompt:
```bash
python generate.py --prompt "What is the capital of France?" --max-tokens 200
```

Commands in interactive mode:
- `:temp <value>` — set temperature (e.g., `:temp 0.5`)
- `:topk <value>` — set top-k sampling
- `:tokens <value>` — set max output tokens
- `:quit` — exit

### 5. Export to GGUF

```bash
python export_gguf.py
```

Creates `checkpoints/model.gguf` compatible with llama.cpp and Ollama.

### 6. Run with Ollama

```bash
ollama create suryallm -f Modelfile
ollama run suryallm
```

## How It Works

### Tokenizer (tokenizer.py)
Builds a Byte Pair Encoding vocabulary from raw text. Starts with individual bytes (256 tokens) + special tokens, then iteratively merges the most frequent pairs until reaching the target vocab size (4096).

### Model (model.py)
LLaMA-style transformer with:
- **RMSNorm** instead of LayerNorm (simpler, no mean subtraction)
- **Rotary Position Embeddings** (RoPE) for position encoding
- **SwiGLU** activation in feed-forward layers (better than ReLU/GELU)
- **Pre-norm** architecture (normalize before attention/FFN)
- **No bias** in linear layers

### Training (train.py)
- AdamW optimizer with weight decay
- Cosine learning rate schedule with linear warmup
- Gradient clipping to prevent exploding gradients
- Periodic evaluation on validation set
- Best checkpoint saved based on validation loss

### Generation (generate.py)
Autoregressive text generation with:
- **Temperature** scaling to control randomness
- **Top-k** sampling (only consider top k tokens)
- **Top-p** (nucleus) sampling (consider tokens covering p probability mass)

## Chat with Feedback (Auto-Improve)

Chat with the model and correct wrong answers. Corrections are saved and the model retrains automatically:

```bash
python chat.py                    # chat + auto-retrain every 10 corrections
python chat.py --retrain-every 5  # retrain after every 5 corrections
python chat.py --no-retrain       # collect corrections only, retrain later
```

How it works:
1. You ask a question
2. Model answers
3. Press Enter if correct, or type the right answer
4. Corrections save to `data/corrections.txt`
5. After enough corrections, model auto-retrains and reloads

Commands during chat:
- `:retrain` — retrain now with collected corrections
- `:stats` — show correction count
- `:quit` — exit (offers to retrain if corrections pending)

## Resume Training

Add new data or corrections, then resume without starting over:

```bash
python run_all.py --resume    # resume training + export
python train.py --resume      # resume training only
```

## Tips for Better Results

1. **More data**: Add more `.txt` files to `data/`. Aim for 1MB+ of text.
2. **Use chat.py**: Chat with the model and correct wrong answers — the feedback loop steadily improves it.
3. **More epochs**: Increase `max_epochs` in `config.py`. 50-100 epochs works well.
4. **Adjust temperature**: Lower temperature (0.3-0.5) gives more focused output; higher (0.8-1.0) gives more creative output.
5. **Bigger model**: Increase `dim`, `n_layers`, `n_heads` in config — but training will be slower on CPU.
6. **Use GPU**: Train on Lightning AI or Google Colab for 50-100x speedup.

## Requirements

- Python 3.10+
- PyTorch 2.0+ (CPU)
- numpy
- tqdm
- gguf (for export)
