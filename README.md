# suryaLLM

A from-scratch LLM built in PyTorch for learning purposes. Implements a LLaMA-style decoder-only transformer that trains on CPU and exports to GGUF format for running via Ollama.

## Architecture

- **Model**: LLaMA-style decoder-only transformer (~30M parameters)
- **Tokenizer**: Byte Pair Encoding (BPE) built from scratch
- **Features**: RMSNorm, Rotary Position Embeddings (RoPE), SwiGLU activation, Grouped Query Attention
- **RAG**: BM25-based knowledge retrieval for accurate answers
- **Distillation**: Learn from bigger Ollama models (Llama, Mistral, etc.)
- **Config**: dim=512, 8 layers, 8 heads, vocab=8192, context=512 tokens

## Project Structure

```
├── config.py           # Model & training hyperparameters
├── tokenizer.py        # BPE tokenizer (train + encode/decode)
├── model.py            # Transformer architecture (RMSNorm, RoPE, Attention, FFN)
├── dataset.py          # Data loading, tokenization, train/val split
├── train.py            # Training loop (AdamW, cosine LR, gradient clipping)
├── generate.py         # Interactive text generation (top-k, top-p sampling)
├── export_gguf.py      # Export trained model to GGUF format
├── create_dataset.py        # Script to generate Q&A + GK training data
├── create_ncert_ssc.py      # NCERT Class 1-12 + SSC GK India dataset
├── create_school_dataset.py # Comprehensive 12th grade 5-subject dataset
├── create_rag_dataset.py    # RAG-format training data (context + Q + A)
├── download_data.py         # Download 50MB open-source data (WikiText, Gutenberg)
├── distill_from_ollama.py   # Knowledge distillation from Ollama models
├── knowledge_base.py        # BM25 knowledge base for RAG
├── rag_chat.py              # RAG-enhanced smart chat (recommended)
├── chat.py                  # Basic chat with live learning
├── run_all.py               # Single command to run full pipeline
├── Modelfile                # Ollama model configuration
├── data/                    # Training text files (.txt) + corrections
└── checkpoints/             # Saved model checkpoints, tokenizer & knowledge base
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

## RAG Chat (Recommended)

RAG (Retrieval-Augmented Generation) retrieves relevant knowledge before answering, so even a small model gives accurate answers:

```bash
python rag_chat.py                    # RAG-enhanced chat
python rag_chat.py --rebuild          # rebuild knowledge base from data/
python rag_chat.py --no-rag           # disable RAG, use raw model
python rag_chat.py --top-k 5          # retrieve more context chunks
```

RAG commands:
- `:add <text>` — add new knowledge instantly (no retraining!)
- `:search <query>` — test what the retrieval finds
- `:stats` — knowledge base statistics
- `:rag on/off` — toggle RAG on/off
- `:save` — save knowledge base

## Knowledge Distillation from Ollama

Use a bigger model (Llama 3, Mistral, Phi-3) as a teacher to generate training data:

```bash
ollama pull llama3                                     # get a teacher model
python distill_from_ollama.py                          # generate ~200 Q&A pairs
python distill_from_ollama.py --model mistral          # use specific model
python distill_from_ollama.py --count 500              # more pairs
python distill_from_ollama.py --topics science,history # specific topics
python distill_from_ollama.py --list-models            # show available models
```

After distillation:
```bash
python run_all.py --resume    # retrain with new data
python rag_chat.py --rebuild  # rebuild knowledge base
```

## Tips for Better Results

1. **Use RAG chat**: `python rag_chat.py` — retrieves knowledge before answering, far more accurate.
2. **Distill from Ollama**: Use `distill_from_ollama.py` to generate training data from bigger models.
3. **More data**: Add `.txt` files to `data/` or use `download_data.py` for open-source data.
4. **Use GPU**: Train on Lightning AI or Google Colab for 50-100x speedup.
5. **Adjust temperature**: Lower (0.3-0.5) for focused output; higher (0.8-1.0) for creative output.
6. **Add knowledge on the fly**: Use `:add` in RAG chat — instant, no retraining needed.

## Requirements

- Python 3.10+
- PyTorch 2.0+ (CPU)
- numpy
- tqdm
- gguf (for export)
