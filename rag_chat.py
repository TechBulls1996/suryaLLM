"""
RAG-Enhanced Chat for suryaLLM.

Instead of relying only on what the model memorized during training,
this retrieves relevant knowledge from a searchable database and
feeds it as context — so even a small model can answer accurately.

How it works:
  1. User asks a question
  2. BM25 search finds the most relevant knowledge chunks
  3. Retrieved context is prepended to the prompt
  4. Model generates an answer using the context

Commands:
  :add <text>     — Add new knowledge to the database
  :search <query> — Test what the retrieval finds
  :stats          — Show knowledge base stats
  :save           — Save knowledge base to disk
  :help           — Show commands
  :quit           — Exit

Usage:
    python rag_chat.py                     # RAG chat (default)
    python rag_chat.py --rebuild           # Rebuild knowledge base from data/
    python rag_chat.py --no-rag            # Disable RAG, use raw model only
    python rag_chat.py --top-k 5           # Retrieve more context chunks
"""

import argparse
import os

import torch
import torch.nn.functional as F

from config import ModelConfig
from knowledge_base import KnowledgeBase, build_knowledge_base
from model import Transformer
from tokenizer import Tokenizer

CHECKPOINT_PATH = "checkpoints/checkpoint_best.pt"
TOKENIZER_PATH = "checkpoints/tokenizer.json"
KB_PATH = "checkpoints/knowledge_base.json"
CUSTOM_KNOWLEDGE_FILE = "data/user_knowledge.txt"


def load_model(device):
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    cfg = checkpoint.get("model_config", {})
    model_config = ModelConfig(**cfg)
    model = Transformer(model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    return model, tokenizer, model_config


def load_knowledge_base(rebuild=False):
    if rebuild or not os.path.exists(KB_PATH):
        print("  Building knowledge base from training data...")
        return build_knowledge_base(save_path=KB_PATH)
    return KnowledgeBase.load(KB_PATH)


def format_rag_prompt(question, context_chunks):
    if not context_chunks:
        return f"Question: {question}\nAnswer:"

    context_parts = []
    for i, chunk in enumerate(context_chunks, 1):
        text = chunk["text"].strip()
        if len(text) > 300:
            text = text[:300] + "..."
        context_parts.append(text)

    context = "\n".join(context_parts)
    return f"Context: {context}\nQuestion: {question}\nAnswer:"


def generate_answer(model, tokenizer, prompt, device, max_tokens=200,
                    temperature=0.7, top_k=40, top_p=0.9):
    model.eval()
    tokens = tokenizer.encode(prompt)
    max_ctx = model.config.max_seq_len
    if len(tokens) > max_ctx - 50:
        tokens = tokens[-(max_ctx - 50):]

    idx = torch.tensor([tokens], dtype=torch.long, device=device)

    with torch.no_grad():
        for _ in range(max_tokens):
            if idx.size(1) >= max_ctx:
                idx = idx[:, -max_ctx:]

            logits, _ = model(idx)
            logits = logits[:, -1, :] / max(temperature, 1e-8)

            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cumulative = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                mask = cumulative - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[mask] = float("-inf")
                logits = sorted_logits.scatter(1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)

            decoded = tokenizer.decode([next_token.item()])
            if decoded in ["<|endoftext|>", "\n\n\n"]:
                break

    all_tokens = idx[0].tolist()
    generated = all_tokens[len(tokens):]
    text = tokenizer.decode(generated)

    for stop in ["\nQuestion:", "\nContext:", "\n\n\n", "<|endoftext|>"]:
        if stop in text:
            text = text[:text.index(stop)]

    return text.strip()


def add_user_knowledge(kb, text, source="user"):
    kb.add_document(text, source=source)
    kb.build_index()

    os.makedirs(os.path.dirname(CUSTOM_KNOWLEDGE_FILE) or ".", exist_ok=True)
    with open(CUSTOM_KNOWLEDGE_FILE, "a", encoding="utf-8") as f:
        f.write(f"\n\n{text}")

    print(f"  Added to knowledge base ({len(kb.chunks)} total chunks)")


def main():
    parser = argparse.ArgumentParser(description="suryaLLM RAG Chat")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild knowledge base from data/")
    parser.add_argument("--no-rag", action="store_true", help="Disable RAG, use raw model")
    parser.add_argument("--top-k", type=int, default=3, help="Number of context chunks to retrieve")
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 55)
    print("  suryaLLM — RAG-Enhanced Chat")
    print("=" * 55)

    print(f"\n  Loading model ({args.device})...")
    model, tokenizer, model_config = load_model(args.device)
    model.eval()

    if not args.no_rag:
        print("  Loading knowledge base...")
        kb = load_knowledge_base(rebuild=args.rebuild)
        s = kb.stats()
        print(f"  Knowledge: {s['total_chunks']} chunks, {s['unique_terms']} terms")
        rag_enabled = True
    else:
        kb = None
        rag_enabled = False
        print("  RAG disabled — using raw model only")

    print(f"\n  Model: {model.count_parameters() / 1e6:.1f}M params")
    print(f"  RAG: {'ON' if rag_enabled else 'OFF'}")
    print(f"  Context chunks: {args.top_k}")
    print(f"\n  Commands: :add, :search, :stats, :save, :help, :quit")
    print("-" * 55)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in [":quit", ":exit", ":q"]:
            if kb:
                kb.save(KB_PATH)
            print("Goodbye!")
            break

        if user_input.lower() == ":help":
            print("  :add <text>     — Add knowledge to the database")
            print("  :search <query> — Test retrieval (see what context is found)")
            print("  :stats          — Knowledge base statistics")
            print("  :save           — Save knowledge base")
            print("  :rag on/off     — Toggle RAG")
            print("  :quit           — Exit")
            continue

        if user_input.lower().startswith(":add "):
            text = user_input[5:].strip()
            if text and kb:
                add_user_knowledge(kb, text)
            elif not kb:
                print("  RAG is disabled. Start with --rebuild to enable.")
            continue

        if user_input.lower().startswith(":search "):
            query = user_input[8:].strip()
            if query and kb:
                results = kb.search(query, top_k=5)
                print(f"\n  Top {len(results)} results for: '{query}'")
                for i, r in enumerate(results, 1):
                    preview = r["text"][:120].replace("\n", " ")
                    print(f"  {i}. [{r['score']:.2f}] {preview}...")
                    print(f"     Source: {r['source']}")
            continue

        if user_input.lower() == ":stats":
            if kb:
                s = kb.stats()
                print(f"  Chunks: {s['total_chunks']}")
                print(f"  Terms:  {s['unique_terms']}")
                print(f"  Avg chunk length: {s['avg_chunk_length']:.0f} tokens")
                print(f"  Sources: {', '.join(s['sources'][:10])}")
            else:
                print("  RAG is disabled.")
            continue

        if user_input.lower() == ":save":
            if kb:
                kb.save(KB_PATH)
            continue

        if user_input.lower().startswith(":rag"):
            toggle = user_input[4:].strip().lower()
            if toggle == "off":
                rag_enabled = False
                print("  RAG disabled")
            elif toggle == "on" and kb:
                rag_enabled = True
                print("  RAG enabled")
            elif toggle == "on":
                print("  No knowledge base. Run with --rebuild first.")
            continue

        if user_input.startswith(":"):
            print("  Unknown command. Type :help")
            continue

        context_chunks = []
        if rag_enabled and kb:
            context_chunks = kb.search(user_input, top_k=args.top_k)

        prompt = format_rag_prompt(user_input, context_chunks)

        answer = generate_answer(
            model, tokenizer, prompt, args.device,
            temperature=args.temperature,
        )

        if rag_enabled and context_chunks:
            sources = set(r["source"] for r in context_chunks)
            print(f"\n  [RAG: {len(context_chunks)} chunks from {', '.join(sources)}]")

        print(f"\nsuryaLLM: {answer}")


if __name__ == "__main__":
    main()
