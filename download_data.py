"""
Download open-source text data for training suryaLLM.

Sources:
  - WikiText-103: Wikipedia articles (cleaned, high quality)
  - Project Gutenberg: Public domain English literature
  - Simple Wikipedia: Simpler language, good for learning

Target: ~50 MB of diverse, high-quality text.
No extra dependencies — uses only urllib (built-in).

Usage:
    python download_data.py                # download ~50 MB
    python download_data.py --size 100     # download ~100 MB
"""

import argparse
import io
import json
import os
import re
import urllib.request
import zipfile

DATA_DIR = "data"
CHUNK_SIZE = 8192


def download_file(url, desc="Downloading"):
    print(f"  {desc}...")
    print(f"    URL: {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "suryaLLM-training/1.0"})
        response = urllib.request.urlopen(req, timeout=120)
        data = b""
        while True:
            chunk = response.read(CHUNK_SIZE)
            if not chunk:
                break
            data += chunk
            mb = len(data) / (1024 * 1024)
            print(f"\r    Downloaded: {mb:.1f} MB", end="", flush=True)
        print()
        return data
    except Exception as e:
        print(f"\n    Failed: {e}")
        return None


def clean_text(text):
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    text = text.strip()
    return text


def download_wikitext():
    """Download WikiText-103 raw (Wikipedia articles)."""
    print("\n[1/3] WikiText-103 (Wikipedia articles)")
    url = "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-103-raw-v1.zip"
    data = download_file(url, "Downloading WikiText-103")
    if data is None:
        return ""

    print("  Extracting...")
    text = ""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            if name.endswith(".raw") and "train" in name:
                with zf.open(name) as f:
                    raw = f.read().decode("utf-8", errors="replace")
                    text += raw
                    print(f"    {name}: {len(raw) / (1024*1024):.1f} MB")

    text = clean_wiki_text(text)
    return text


def clean_wiki_text(text):
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        line = line.strip()
        if not line:
            cleaned.append("")
            continue
        if line.startswith("= ") and line.endswith(" ="):
            continue
        if line.startswith("= = ") and line.endswith(" = ="):
            continue
        if line.startswith("= = = ") and line.endswith(" = = ="):
            continue
        if len(line) < 20:
            continue
        cleaned.append(line)

    text = "\n".join(cleaned)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def download_gutenberg_books():
    """Download classic public domain books from Project Gutenberg."""
    print("\n[2/3] Project Gutenberg (Classic Literature)")

    books = [
        (1342, "Pride and Prejudice - Jane Austen"),
        (11, "Alice in Wonderland - Lewis Carroll"),
        (1661, "Sherlock Holmes - Arthur Conan Doyle"),
        (84, "Frankenstein - Mary Shelley"),
        (2701, "Moby Dick - Herman Melville"),
        (1952, "The Yellow Wallpaper - Charlotte Perkins Gilman"),
        (174, "The Picture of Dorian Gray - Oscar Wilde"),
        (345, "Dracula - Bram Stoker"),
        (1232, "The Prince - Niccolo Machiavelli"),
        (76, "Adventures of Huckleberry Finn - Mark Twain"),
        (98, "A Tale of Two Cities - Charles Dickens"),
        (2542, "A Doll's House - Henrik Ibsen"),
        (1080, "A Modest Proposal - Jonathan Swift"),
        (5200, "Metamorphosis - Franz Kafka"),
        (36, "The War of the Worlds - H.G. Wells"),
        (43, "The Strange Case of Dr. Jekyll and Mr. Hyde - Robert Louis Stevenson"),
        (120, "Treasure Island - Robert Louis Stevenson"),
        (219, "Heart of Darkness - Joseph Conrad"),
        (1400, "Great Expectations - Charles Dickens"),
        (16328, "Beowulf"),
        (28054, "The Brothers Karamazov - Fyodor Dostoevsky"),
        (2600, "War and Peace - Leo Tolstoy"),
        (1260, "Jane Eyre - Charlotte Bronte"),
        (4300, "Ulysses - James Joyce"),
        (160, "The Awakening - Kate Chopin"),
        (514, "Little Women - Louisa May Alcott"),
        (55, "The Wonderful Wizard of Oz - L. Frank Baum"),
        (1322, "Leaves of Grass - Walt Whitman"),
        (100, "The Complete Works of Shakespeare"),
        (3207, "Leviathan - Thomas Hobbes"),
    ]

    all_text = []
    for book_id, title in books:
        url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
        data = download_file(url, f"  {title}")
        if data:
            text = data.decode("utf-8", errors="replace")
            text = clean_gutenberg(text)
            if len(text) > 1000:
                all_text.append(text)
                print(f"    -> {len(text) / 1024:.0f} KB")

    return "\n\n".join(all_text)


def clean_gutenberg(text):
    start_markers = [
        "*** START OF THE PROJECT GUTENBERG",
        "*** START OF THIS PROJECT GUTENBERG",
        "***START OF THE PROJECT GUTENBERG",
    ]
    end_markers = [
        "*** END OF THE PROJECT GUTENBERG",
        "*** END OF THIS PROJECT GUTENBERG",
        "***END OF THE PROJECT GUTENBERG",
        "End of the Project Gutenberg",
        "End of Project Gutenberg",
    ]

    for marker in start_markers:
        idx = text.find(marker)
        if idx != -1:
            next_newline = text.find("\n", idx)
            if next_newline != -1:
                text = text[next_newline + 1:]
            break

    for marker in end_markers:
        idx = text.find(marker)
        if idx != -1:
            text = text[:idx]
            break

    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def download_simple_wikipedia():
    """Download Simple English Wikipedia abstracts."""
    print("\n[3/3] Simple Wikipedia (abstracts)")

    url = "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-abstract.xml"
    data = download_file(url, "Downloading Simple Wikipedia abstracts")
    if data is None:
        return ""

    text = data.decode("utf-8", errors="replace")

    abstracts = re.findall(r"<abstract>(.*?)</abstract>", text, re.DOTALL)
    cleaned = []
    for abstract in abstracts:
        abstract = clean_text(abstract).strip()
        if len(abstract) > 100 and not abstract.startswith("{{"):
            cleaned.append(abstract)

    print(f"  Extracted {len(cleaned)} abstracts")
    return "\n\n".join(cleaned)


def main():
    parser = argparse.ArgumentParser(description="Download open-source training data")
    parser.add_argument("--size", type=int, default=50,
                        help="Target size in MB (default: 50)")
    parser.add_argument("--skip-wiki", action="store_true",
                        help="Skip WikiText download")
    parser.add_argument("--skip-gutenberg", action="store_true",
                        help="Skip Gutenberg download")
    parser.add_argument("--skip-simple", action="store_true",
                        help="Skip Simple Wikipedia download")
    args = parser.parse_args()

    print("=" * 60)
    print(f"  Downloading Open-Source Training Data (~{args.size} MB)")
    print("=" * 60)

    os.makedirs(DATA_DIR, exist_ok=True)

    all_texts = {}

    if not args.skip_wiki:
        wiki_text = download_wikitext()
        if wiki_text:
            all_texts["wikitext"] = wiki_text
            print(f"  WikiText: {len(wiki_text) / (1024*1024):.1f} MB")

    if not args.skip_gutenberg:
        gutenberg_text = download_gutenberg_books()
        if gutenberg_text:
            all_texts["gutenberg"] = gutenberg_text
            print(f"  Gutenberg: {len(gutenberg_text) / (1024*1024):.1f} MB")

    if not args.skip_simple:
        simple_text = download_simple_wikipedia()
        if simple_text:
            all_texts["simple_wiki"] = simple_text
            print(f"  Simple Wikipedia: {len(simple_text) / (1024*1024):.1f} MB")

    if not all_texts:
        print("\n  ERROR: No data downloaded. Check your internet connection.")
        return

    total_chars = sum(len(t) for t in all_texts.values())
    target_chars = args.size * 1024 * 1024

    print(f"\n  Total downloaded: {total_chars / (1024*1024):.1f} MB")

    if total_chars > target_chars:
        print(f"  Trimming to ~{args.size} MB...")
        ratio = target_chars / total_chars
        for key in all_texts:
            trim_len = int(len(all_texts[key]) * ratio)
            last_period = all_texts[key].rfind(".", 0, trim_len)
            if last_period > 0:
                trim_len = last_period + 1
            all_texts[key] = all_texts[key][:trim_len]

    for name, text in all_texts.items():
        filepath = os.path.join(DATA_DIR, f"opensource_{name}.txt")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(text)
        size_mb = len(text) / (1024 * 1024)
        print(f"  Saved: {filepath} ({size_mb:.1f} MB)")

    final_size = sum(os.path.getsize(os.path.join(DATA_DIR, f"opensource_{k}.txt"))
                     for k in all_texts)
    print(f"\n{'=' * 60}")
    print(f"  Download complete: {final_size / (1024*1024):.1f} MB of training data")
    print(f"  Files saved in {DATA_DIR}/")
    print(f"{'=' * 60}")
    print(f"\nNext: python run_all.py   (or python train.py on GPU)")


if __name__ == "__main__":
    main()
