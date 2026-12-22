"""
Byte Pair Encoding tokenizer built from scratch.

The algorithm:
1. Start with individual bytes (0-255) as the base vocabulary
2. Count frequency of adjacent token pairs in the training data
3. Merge the most frequent pair into a new token
4. Repeat until desired vocabulary size is reached
"""

import json
import os


class Tokenizer:
    ENDOFTEXT = "<|endoftext|>"

    def __init__(self):
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {}
        self.special_tokens: dict[str, int] = {self.ENDOFTEXT: 256}
        self.inverse_special: dict[int, str] = {256: self.ENDOFTEXT}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def eos_id(self) -> int:
        return self.special_tokens[self.ENDOFTEXT]

    @property
    def bos_id(self) -> int:
        return self.special_tokens[self.ENDOFTEXT]

    def _get_pair_counts(self, ids: list[int]) -> dict[tuple[int, int], int]:
        counts: dict[tuple[int, int], int] = {}
        for i in range(len(ids) - 1):
            pair = (ids[i], ids[i + 1])
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _merge_pair(self, ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        merged = []
        i = 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    def train(self, text: str, vocab_size: int, verbose: bool = True):
        assert vocab_size >= 257, "vocab_size must be >= 257 (256 bytes + 1 special token)"
        num_merges = vocab_size - 256 - len(self.special_tokens)

        text_bytes = text.encode("utf-8")
        ids = list(text_bytes)
        original_len = len(ids)

        if verbose:
            print(f"Training BPE tokenizer: {original_len:,} bytes -> {vocab_size} vocab")

        self.merges = {}
        for i in range(num_merges):
            counts = self._get_pair_counts(ids)
            if not counts:
                if verbose:
                    print(f"  No more pairs to merge at step {i}")
                break
            best_pair = max(counts, key=counts.get)
            new_id = 256 + len(self.special_tokens) + i
            ids = self._merge_pair(ids, best_pair, new_id)
            self.merges[best_pair] = new_id

            if verbose and (i + 1) % 500 == 0:
                ratio = original_len / len(ids)
                print(f"  merge {i + 1}/{num_merges}: {best_pair} -> {new_id} | compression: {ratio:.2f}x")

        self._build_vocab()

        if verbose:
            ratio = original_len / len(ids)
            print(f"  Final: {len(self.merges)} merges, {self.vocab_size} tokens, {ratio:.2f}x compression")

    def _build_vocab(self):
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        for special, idx in self.special_tokens.items():
            self.vocab[idx] = special.encode("utf-8")
        for (p0, p1), idx in self.merges.items():
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]

    def encode(self, text: str) -> list[int]:
        result: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for special, idx in self.special_tokens.items():
                if text[i:].startswith(special):
                    result.append(idx)
                    i += len(special)
                    matched = True
                    break
            if not matched:
                next_special = len(text)
                for special in self.special_tokens:
                    pos = text.find(special, i)
                    if pos != -1 and pos < next_special:
                        next_special = pos
                chunk = text[i:next_special]
                # Encode line-by-line to keep each _apply_merges call fast
                for line in chunk.split("\n"):
                    if line:
                        tokens = list(line.encode("utf-8"))
                        tokens = self._apply_merges(tokens)
                        result.extend(tokens)
                    result.append(ord("\n"))
                # Remove trailing newline added by split
                if result and result[-1] == ord("\n"):
                    result.pop()
                i = next_special

        return result

    def _apply_merges(self, ids: list[int]) -> list[int]:
        if len(ids) < 2:
            return ids
        while True:
            # Only check pairs that actually exist in our merge table
            best_pair = None
            best_rank = float("inf")
            for j in range(len(ids) - 1):
                pair = (ids[j], ids[j + 1])
                rank = self.merges.get(pair, float("inf"))
                if rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank == float("inf"):
                break
            ids = self._merge_pair(ids, best_pair, self.merges[best_pair])
        return ids

    def decode(self, ids: list[int]) -> str:
        parts = []
        for idx in ids:
            if idx in self.inverse_special:
                parts.append(self.inverse_special[idx].encode("utf-8"))
            elif idx in self.vocab:
                parts.append(self.vocab[idx])
            else:
                parts.append(b"?")
        return b"".join(parts).decode("utf-8", errors="replace")

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "merges": {f"{k[0]},{k[1]}": v for k, v in self.merges.items()},
            "special_tokens": self.special_tokens,
            "vocab_size": self.vocab_size,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        tok = cls()
        tok.merges = {
            tuple(int(x) for x in k.split(",")): v
            for k, v in data["merges"].items()
        }
        tok.special_tokens = data["special_tokens"]
        tok.inverse_special = {v: k for k, v in tok.special_tokens.items()}
        tok._build_vocab()
        return tok

    def get_merge_list(self) -> list[str]:
        """Return merges as 'token1 token2' strings for GGUF export."""
        result = []
        for (p0, p1), _ in self.merges.items():
            t0 = self.vocab[p0].decode("utf-8", errors="replace")
            t1 = self.vocab[p1].decode("utf-8", errors="replace")
            result.append(f"{t0} {t1}")
        return result

    def get_token_list(self) -> list[str]:
        """Return all tokens as strings for GGUF export."""
        tokens = []
        for idx in range(self.vocab_size):
            if idx in self.inverse_special:
                tokens.append(self.inverse_special[idx])
            elif idx in self.vocab:
                try:
                    tokens.append(self.vocab[idx].decode("utf-8"))
                except UnicodeDecodeError:
                    tokens.append(self.vocab[idx].decode("latin-1"))
            else:
                tokens.append(f"[UNK{idx}]")
        return tokens
