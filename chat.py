"""
Interactive chat with LIVE learning.

The model updates its weights immediately after each correction — no full
retrain needed. It runs a few gradient steps on the correct Q&A pair so the
fix takes effect on the very next question.

Usage:
    python chat.py                        # live learning (default)
    python chat.py --learn-steps 20       # more steps per correction (slower but stronger)
    python chat.py --no-learn             # collect corrections only, no live update
    python chat.py --device cuda          # use GPU
"""

import argparse
import os

import torch
import torch.nn.functional as F

from config import ModelConfig
from model import Transformer
from tokenizer import Tokenizer

CORRECTIONS_FILE = "data/corrections.txt"
CHECKPOINT_PATH = "checkpoints/checkpoint_best.pt"
TOKENIZER_PATH = "checkpoints/tokenizer.json"

LIVE_LR = 1e-4
LIVE_STEPS = 10
REPEAT_FACTOR = 3


def load_model(device: str = "cpu"):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    mc = checkpoint["model_config"]
    model_config = ModelConfig(**mc)
    model = Transformer(model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    tokenizer = Tokenizer.load(TOKENIZER_PATH)
    n_params = model.count_parameters()
    print(f"  Model: {n_params / 1e6:.1f}M params")
    return model, tokenizer, model_config


def generate_answer(model, tokenizer, question, device="cpu"):
    model.eval()
    prompt = f"Question: {question}\nAnswer:"
    tokens = tokenizer.encode(prompt)
    idx = torch.tensor([tokens], dtype=torch.long, device=device)
    output = model.generate(idx, max_new_tokens=150, temperature=0.3, top_k=40, top_p=0.9)
    generated = output[0].tolist()

    eos = tokenizer.eos_id
    if eos in generated[len(tokens):]:
        eos_pos = generated.index(eos, len(tokens))
        generated = generated[:eos_pos]

    text = tokenizer.decode(generated)
    if "Answer:" in text:
        answer = text.split("Answer:", 1)[1].strip()
    else:
        answer = text[len(prompt):].strip()

    if "Question:" in answer:
        answer = answer.split("Question:")[0].strip()

    return answer


def live_learn(model, tokenizer, optimizer, question, correct_answer, device, steps):
    """Fine-tune the model on one Q&A pair right now."""
    model.train()

    qa_text = f"Question: {question}\nAnswer: {correct_answer}\n"
    tokens = tokenizer.encode(qa_text)

    if len(tokens) < 3:
        print("  (too short to learn from)")
        return 0.0

    tokens_t = torch.tensor([tokens] * REPEAT_FACTOR, dtype=torch.long, device=device)
    x = tokens_t[:, :-1]
    y = tokens_t[:, 1:]

    total_loss = 0.0
    for step in range(steps):
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / steps
    model.eval()
    return avg_loss


def save_correction(question, correct_answer):
    os.makedirs(os.path.dirname(CORRECTIONS_FILE), exist_ok=True)
    with open(CORRECTIONS_FILE, "a", encoding="utf-8") as f:
        f.write(f"Question: {question}\nAnswer: {correct_answer}\n\n")


def save_checkpoint(model, model_config, optimizer):
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    ckpt["model"] = model.state_dict()
    ckpt["optimizer"] = optimizer.state_dict()
    ckpt["model_config"] = {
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
    }
    torch.save(ckpt, CHECKPOINT_PATH)


def count_corrections():
    if not os.path.exists(CORRECTIONS_FILE):
        return 0
    with open(CORRECTIONS_FILE, "r", encoding="utf-8") as f:
        return f.read().count("Question:")


def main():
    parser = argparse.ArgumentParser(description="Chat with suryaLLM — live learning")
    parser.add_argument("--learn-steps", type=int, default=LIVE_STEPS,
                        help=f"Gradient steps per correction (default: {LIVE_STEPS})")
    parser.add_argument("--no-learn", action="store_true",
                        help="Collect corrections only, no live update")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 50)
    print("  suryaLLM — Live Learning Chat")
    print("=" * 50)

    model, tokenizer, model_config = load_model(args.device)
    model.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LIVE_LR, weight_decay=0.01)

    session_corrections = 0
    total_corrections = count_corrections()

    mode = "OFF" if args.no_learn else f"ON ({args.learn_steps} steps/correction)"
    print(f"\n  Live learning: {mode}")
    print(f"  Past corrections: {total_corrections}")
    print()
    print("  Ask a question. After the answer:")
    print("    Enter      = answer is correct")
    print("    Type text  = correct answer (model learns immediately)")
    print("    :test      = re-test the last corrected question")
    print("    :save      = save model checkpoint")
    print("    :stats     = show stats")
    print("    :quit      = exit")
    print()

    last_question = None

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question == ":quit":
            break
        if question == ":save":
            save_checkpoint(model, model_config, optimizer)
            print("  Checkpoint saved.\n")
            continue
        if question == ":stats":
            print(f"  Session corrections: {session_corrections}")
            print(f"  Total corrections: {count_corrections()}")
            print()
            continue
        if question == ":test":
            if last_question is None:
                print("  No question to re-test.\n")
                continue
            question = last_question
            print(f"  Re-testing: {question}")
            answer = generate_answer(model, tokenizer, question, args.device)
            print(f"\n  Bot: {answer}\n")
            continue

        answer = generate_answer(model, tokenizer, question, args.device)
        print(f"\nBot: {answer}\n")

        try:
            feedback = input("  [Enter=correct, or type the right answer]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if feedback == "" or feedback == ":skip":
            if feedback == "":
                print("  OK\n")
            continue

        save_correction(question, feedback)
        session_corrections += 1

        if not args.no_learn:
            avg_loss = live_learn(model, tokenizer, optimizer, question, feedback,
                                 args.device, args.learn_steps)
            print(f"  Learned! (loss: {avg_loss:.3f}) — try asking again with :test\n")
        else:
            print(f"  Saved correction.\n")

        last_question = question

    if session_corrections > 0:
        print(f"\n  {session_corrections} corrections this session.")
        try:
            ans = input("  Save updated model? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans != "n":
            save_checkpoint(model, model_config, optimizer)
            print("  Model saved with all live updates!")

    print(f"\n  Session: {session_corrections} corrections")
    print(f"  Total: {count_corrections()} in {CORRECTIONS_FILE}")


if __name__ == "__main__":
    main()
