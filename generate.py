"""
Interactive text generation from a trained checkpoint.

Usage:
    python generate.py                           # interactive mode
    python generate.py --prompt "Once upon"      # single prompt
    python generate.py --checkpoint path/to/ckpt # specific checkpoint
"""

import argparse

import torch

from config import ModelConfig
from model import Transformer
from tokenizer import Tokenizer


def load_model(checkpoint_path: str, device: str = "cpu") -> tuple[Transformer, Tokenizer]:
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    mc = checkpoint["model_config"]
    model_config = ModelConfig(**mc)
    model = Transformer(model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer_path = checkpoint_path.rsplit("/", 1)[0] + "/tokenizer.json"
    tokenizer_path = tokenizer_path.replace("\\", "/")
    tokenizer = Tokenizer.load(tokenizer_path)

    n_params = model.count_parameters()
    print(f"Model loaded: {n_params / 1e6:.1f}M params, vocab={model_config.vocab_size}")
    return model, tokenizer


def generate_text(
    model: Transformer,
    tokenizer: Tokenizer,
    prompt: str,
    max_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    device: str = "cpu",
) -> str:
    tokens = tokenizer.encode(prompt)
    idx = torch.tensor([tokens], dtype=torch.long, device=device)

    output = model.generate(idx, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k, top_p=top_p)
    generated = output[0].tolist()

    eos = tokenizer.eos_id
    if eos in generated[len(tokens) :]:
        eos_pos = generated.index(eos, len(tokens))
        generated = generated[:eos_pos]

    return tokenizer.decode(generated)


def interactive_mode(model: Transformer, tokenizer: Tokenizer, device: str = "cpu"):
    print("\n" + "=" * 50)
    print("  Interactive Generation")
    print("  Type your prompt and press Enter")
    print("  Commands: :quit, :temp <val>, :topk <val>, :tokens <val>")
    print("=" * 50 + "\n")

    temperature = 0.8
    top_k = 50
    max_tokens = 200

    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not prompt:
            continue
        if prompt == ":quit":
            break
        if prompt.startswith(":temp "):
            temperature = float(prompt.split()[1])
            print(f"  temperature = {temperature}")
            continue
        if prompt.startswith(":topk "):
            top_k = int(prompt.split()[1])
            print(f"  top_k = {top_k}")
            continue
        if prompt.startswith(":tokens "):
            max_tokens = int(prompt.split()[1])
            print(f"  max_tokens = {max_tokens}")
            continue

        text = generate_text(model, tokenizer, prompt, max_tokens=max_tokens, temperature=temperature, top_k=top_k, device=device)
        print(f"\n{text}\n")


def main():
    parser = argparse.ArgumentParser(description="Generate text from trained model")
    parser.add_argument("--checkpoint", default="checkpoints/checkpoint_best.pt")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer = load_model(args.checkpoint, args.device)

    if args.prompt:
        text = generate_text(
            model, tokenizer, args.prompt,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            device=args.device,
        )
        print(text)
    else:
        interactive_mode(model, tokenizer, args.device)


if __name__ == "__main__":
    main()
