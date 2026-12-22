"""Run the full pipeline: dataset -> train -> generate -> export."""

import subprocess
import sys
import time

STEPS = [
    ("1. Generate base dataset",    [sys.executable, "create_dataset.py"]),
    ("2. Generate NCERT + SSC GK",  [sys.executable, "create_ncert_ssc.py"]),
    ("3. Train model",              [sys.executable, "-u", "train.py"]),
    ("4. Export to GGUF",           [sys.executable, "export_gguf.py"]),
]

def run_step(label, cmd):
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}\n")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n  FAILED at: {label}")
        sys.exit(1)

def main():
    start = time.time()
    print("=" * 60)
    print("  suryaLLM — Full Pipeline")
    print("=" * 60)

    for label, cmd in STEPS:
        run_step(label, cmd)

    elapsed = time.time() - start
    mins = int(elapsed // 60)
    secs = int(elapsed % 60)

    print(f"\n{'='*60}")
    print(f"  All done in {mins}m {secs}s")
    print(f"{'='*60}")
    print(f"\nNext steps:")
    print(f"  python generate.py                    # test generation")
    print(f"  ollama create suryallm -f Modelfile   # load into Ollama")
    print(f"  ollama run suryallm                   # chat with your model")

if __name__ == "__main__":
    main()
