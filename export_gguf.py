"""
Export a trained PyTorch checkpoint to GGUF format for use with Ollama/llama.cpp.

The GGUF file contains:
1. Architecture metadata (model dimensions, layer count, etc.)
2. Tokenizer data (vocabulary, merge rules, special tokens)
3. Model weights (tensors in the format llama.cpp expects)

After export, create an Ollama model with:
    ollama create mymodel -f Modelfile
"""

import argparse
import os

import numpy as np
import torch

from config import ModelConfig
from model import Transformer
from tokenizer import Tokenizer


# Mapping from our model's parameter names to GGUF tensor names
TENSOR_NAME_MAP = {
    "tok_embeddings.weight": "token_embd.weight",
    "norm.weight": "output_norm.weight",
    "output.weight": "output.weight",
}


def layer_tensor_map(layer_idx: int) -> dict[str, str]:
    prefix_ours = f"layers.{layer_idx}"
    prefix_gguf = f"blk.{layer_idx}"
    return {
        f"{prefix_ours}.attention_norm.weight": f"{prefix_gguf}.attn_norm.weight",
        f"{prefix_ours}.attention.wq.weight": f"{prefix_gguf}.attn_q.weight",
        f"{prefix_ours}.attention.wk.weight": f"{prefix_gguf}.attn_k.weight",
        f"{prefix_ours}.attention.wv.weight": f"{prefix_gguf}.attn_v.weight",
        f"{prefix_ours}.attention.wo.weight": f"{prefix_gguf}.attn_output.weight",
        f"{prefix_ours}.ffn_norm.weight": f"{prefix_gguf}.ffn_norm.weight",
        f"{prefix_ours}.feed_forward.w_gate.weight": f"{prefix_gguf}.ffn_gate.weight",
        f"{prefix_ours}.feed_forward.w_up.weight": f"{prefix_gguf}.ffn_up.weight",
        f"{prefix_ours}.feed_forward.w_down.weight": f"{prefix_gguf}.ffn_down.weight",
    }


def build_full_tensor_map(n_layers: int) -> dict[str, str]:
    mapping = dict(TENSOR_NAME_MAP)
    for i in range(n_layers):
        mapping.update(layer_tensor_map(i))
    return mapping


def export(checkpoint_path: str, tokenizer_path: str, output_path: str):
    try:
        from gguf import GGUFWriter
    except ImportError:
        print("ERROR: gguf package not installed. Run: pip install gguf")
        return

    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    mc = checkpoint["model_config"]
    model_config = ModelConfig(**mc)
    state_dict = checkpoint["model"]

    print(f"Loading tokenizer: {tokenizer_path}")
    tokenizer = Tokenizer.load(tokenizer_path)

    print(f"Exporting to: {output_path}")
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    writer = GGUFWriter(output_path, "llama")

    # Architecture metadata
    writer.add_context_length(model_config.max_seq_len)
    writer.add_embedding_length(model_config.dim)
    writer.add_block_count(model_config.n_layers)
    writer.add_feed_forward_length(model_config.hidden_dim)
    writer.add_head_count(model_config.n_heads)
    writer.add_head_count_kv(model_config.n_kv_heads)
    writer.add_rope_freq_base(model_config.rope_theta)
    writer.add_layer_norm_rms_epsilon(model_config.norm_eps)

    # Tokenizer metadata
    writer.add_tokenizer_model("gpt2")
    tokens = tokenizer.get_token_list()
    writer.add_token_list(tokens)

    token_types = []
    for i in range(len(tokens)):
        if i in tokenizer.inverse_special:
            token_types.append(3)  # control token
        else:
            token_types.append(1)  # normal token
    writer.add_token_types(token_types)

    merges = tokenizer.get_merge_list()
    writer.add_token_merges(merges)

    writer.add_bos_token_id(tokenizer.bos_id)
    writer.add_eos_token_id(tokenizer.eos_id)
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    # Model tensors
    tensor_map = build_full_tensor_map(model_config.n_layers)

    written = 0
    for our_name, gguf_name in tensor_map.items():
        if our_name not in state_dict:
            # Tied embeddings: output.weight == tok_embeddings.weight
            if our_name == "output.weight" and model_config.tie_embeddings:
                tensor = state_dict["tok_embeddings.weight"]
            else:
                print(f"  WARNING: tensor {our_name} not found in checkpoint, skipping")
                continue
        else:
            tensor = state_dict[our_name]

        data = tensor.float().numpy()
        writer.add_tensor(gguf_name, data)
        written += 1

    print(f"  Wrote {written} tensors")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\nExport complete: {output_path} ({size_mb:.1f} MB)")
    print("\nTo use with Ollama:")
    print(f"  ollama create mymodel -f Modelfile")
    print(f"  ollama run mymodel")


def main():
    parser = argparse.ArgumentParser(description="Export model to GGUF for Ollama")
    parser.add_argument("--checkpoint", default="checkpoints/checkpoint_best.pt")
    parser.add_argument("--tokenizer", default="checkpoints/tokenizer.json")
    parser.add_argument("--output", default="checkpoints/model.gguf")
    args = parser.parse_args()
    export(args.checkpoint, args.tokenizer, args.output)


if __name__ == "__main__":
    main()
