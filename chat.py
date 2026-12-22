"""
Interactive chat with feedback loop.

Users chat with the model. When it gives a wrong answer, they type the
correct one. Corrections are saved and the model retrains automatically
after enough corrections accumulate.

Usage:
    python chat.py                        # chat + collect feedback
    python chat.py --retrain-every 5      # retrain after every 5 corrections
    python chat.py --no-retrain           # collect only, don't auto-retrain
"""

import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

import torch

from config import ModelConfig
from model import Transformer
from tokenizer import Tokenizer

CORRECTIONS_FILE = "data/corrections.txt"
CHECKPOINT_PATH = "checkpoints/checkpoint_best.pt"
TOKENIZER_PATH = "checkpoints/tokenizer.json"


def load_model(device: str = "cpu"):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    mc = checkpoint["model_config"]
    model_config = ModelConfig(**mc)
    model = Transformer(model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokenizer = Tokenizer.load(TOKENIZER_PATH)
    n_params = model.count_parameters()
    print(f"  Model: {n_params / 1e6:.1f}M params")
    return model, tokenizer


def generate_answer(model, tokenizer, question, device="cpu"):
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


def save_correction(question, wrong_answer, correct_answer):
    os.makedirs(os.path.dirname(CORRECTIONS_FILE), exist_ok=True)
    with open(CORRECTIONS_FILE, "a", encoding="utf-8") as f:
        f.write(f"Question: {question}\n")
        f.write(f"Answer: {correct_answer}\n\n")
    return count_corrections()


def count_corrections():
    if not os.path.exists(CORRECTIONS_FILE):
        return 0
    with open(CORRECTIONS_FILE, "r", encoding="utf-8") as f:
        content = f.read()
    return content.count("Question:")


def retrain():
    print("\n" + "=" * 50)
    print("  Auto-retraining with corrections...")
    print("=" * 50)
    result = subprocess.run([sys.executable, "run_all.py", "--resume"])
    if result.returncode == 0:
        print("  Retrain complete! Reloading model...")
        return True
    else:
        print("  Retrain failed. Continuing with current model.")
        return False


def main():
    parser = argparse.ArgumentParser(description="Chat with suryaLLM + feedback loop")
    parser.add_argument("--retrain-every", type=int, default=10,
                        help="Auto-retrain after this many corrections (default: 10)")
    parser.add_argument("--no-retrain", action="store_true",
                        help="Collect corrections only, don't auto-retrain")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    print("=" * 50)
    print("  suryaLLM — Chat with Feedback")
    print("=" * 50)

    model, tokenizer = load_model(args.device)

    total_corrections = count_corrections()
    session_corrections = 0

    print(f"\n  Corrections so far: {total_corrections}")
    print(f"  Auto-retrain: {'off' if args.no_retrain else f'every {args.retrain_every} corrections'}")
    print()
    print("  Ask a question. After the answer:")
    print("    Enter       = answer is correct")
    print("    Type text    = provide the correct answer")
    print("    :skip       = skip rating")
    print("    :retrain    = retrain now with collected corrections")
    print("    :stats      = show correction stats")
    print("    :quit       = exit")
    print()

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
        if question == ":retrain":
            if count_corrections() == 0:
                print("  No corrections to train on.")
                continue
            if retrain():
                model, tokenizer = load_model(args.device)
                session_corrections = 0
            continue
        if question == ":stats":
            print(f"  Total corrections: {count_corrections()}")
            print(f"  This session: {session_corrections}")
            continue

        answer = generate_answer(model, tokenizer, question, args.device)
        print(f"\nBot: {answer}\n")

        try:
            feedback = input("  [Enter=correct, or type the right answer]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if feedback == ":skip":
            continue
        elif feedback == "":
            print("  OK\n")
        else:
            total_corrections = save_correction(question, answer, feedback)
            session_corrections += 1
            print(f"  Saved. ({total_corrections} total corrections)\n")

            if (not args.no_retrain
                    and session_corrections > 0
                    and session_corrections % args.retrain_every == 0):
                print(f"  {session_corrections} corrections this session — triggering auto-retrain...")
                if retrain():
                    model, tokenizer = load_model(args.device)
                    session_corrections = 0

    if session_corrections > 0 and not args.no_retrain:
        print(f"\n  You have {session_corrections} new corrections.")
        try:
            ans = input("  Retrain before exiting? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans == "y":
            retrain()

    print(f"\n  Session: {session_corrections} corrections added")
    print(f"  Total: {count_corrections()} corrections in {CORRECTIONS_FILE}")


if __name__ == "__main__":
    main()
