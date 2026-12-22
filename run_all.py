"""Run the full pipeline: dataset -> train -> generate -> export."""

import argparse
import subprocess
import sys
import time

def run_step(label, cmd):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n  FAILED at: {label}")
        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="suryaLLM full pipeline")
    parser.add_argument("--resume", action="store_true",
                        help="Skip dataset generation, resume training from last checkpoint")
    args = parser.parse_args()

    if args.resume:
        steps = [
            ("1. Resume training",           [sys.executable, "-u", "train.py", "--resume"]),
            ("2. Build knowledge base",      [sys.executable, "knowledge_base.py"]),
            ("3. Export to GGUF",            [sys.executable, "export_gguf.py"]),
        ]
    else:
        steps = [
            ("1. Download open-source data", [sys.executable, "download_data.py"]),
            ("2. Generate base dataset",     [sys.executable, "create_dataset.py"]),
            ("3. Generate NCERT + SSC GK",   [sys.executable, "create_ncert_ssc.py"]),
            ("4. Generate school dataset",   [sys.executable, "create_school_dataset.py"]),
            ("5. Generate RAG dataset",      [sys.executable, "create_rag_dataset.py"]),
            ("6. Generate conversation data",[sys.executable, "create_conversation_dataset.py"]),
            ("7. Train model",               [sys.executable, "-u", "train.py"]),
            ("8. Build knowledge base",      [sys.executable, "knowledge_base.py"]),
            ("9. Export to GGUF",            [sys.executable, "export_gguf.py"]),
        ]

    start = time.time()
    print("=" * 60)
    print(f"  suryaLLM — {'Resume' if args.resume else 'Full'} Pipeline")
    print("=" * 60)

    for label, cmd in steps:
        run_step(label, cmd)

    elapsed = time.time() - start
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)

    print(f"\n{'='*60}")
    print(f"  All done in {mins}m {secs}s")
    print(f"{'='*60}")
    print(f"\nNext steps:")
    print(f"  python rag_chat.py                    # RAG-enhanced chat (recommended)")
    print(f"  python generate.py                    # test raw generation")
    print(f"  ollama create suryallm -f Modelfile   # load into Ollama")
    print(f"  ollama run suryallm                   # chat with your model")

if __name__ == "__main__":
    main()
