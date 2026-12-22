"""
Knowledge Distillation from Ollama models.

Uses a larger model (teacher) running in Ollama to generate high-quality
training data for suryaLLM (student). This is how small models get smart —
they learn from bigger models' outputs.

No extra dependencies — uses urllib to call Ollama's local API.

Usage:
    python distill_from_ollama.py                          # use default model (llama3)
    python distill_from_ollama.py --model mistral          # use specific model
    python distill_from_ollama.py --model phi3 --count 500 # generate 500 pairs
    python distill_from_ollama.py --topics science,history # specific topics only
    python distill_from_ollama.py --list-models            # show available models

Prerequisites:
    1. Install Ollama: https://ollama.com
    2. Pull a model: ollama pull llama3
    3. Ollama runs automatically on http://localhost:11434
"""

import argparse
import json
import os
import random
import time
import urllib.request
import urllib.error

OLLAMA_API = "http://localhost:11434"
DATA_DIR = "data"
OUTPUT_FILE = os.path.join(DATA_DIR, "distilled_knowledge.txt")
RAG_OUTPUT_FILE = os.path.join(DATA_DIR, "distilled_rag.txt")

TOPICS = {
    "science": [
        "Explain how photosynthesis works in plants.",
        "What is the theory of relativity?",
        "How do vaccines work in the human body?",
        "What is quantum mechanics?",
        "Explain the process of cellular respiration.",
        "What are the states of matter and how do they change?",
        "How does the human digestive system work?",
        "What is the electromagnetic spectrum?",
        "Explain how earthquakes happen.",
        "What is natural selection and evolution?",
        "How does the nervous system transmit signals?",
        "What is the structure of an atom?",
        "Explain how batteries produce electricity.",
        "What causes the seasons on Earth?",
        "How do black holes form?",
        "What is the greenhouse effect?",
        "Explain the process of protein synthesis.",
        "What is the difference between mitosis and meiosis?",
        "How do magnets work?",
        "What is the carbon cycle?",
    ],
    "history": [
        "What caused World War I?",
        "Explain the significance of the Industrial Revolution.",
        "What was the Renaissance and why was it important?",
        "Who was Alexander the Great and what did he achieve?",
        "What was the Cold War?",
        "Explain the fall of the Roman Empire.",
        "What was the Indian independence movement?",
        "Who were the Mughal emperors of India?",
        "What caused the American Revolution?",
        "Explain the significance of the Silk Road.",
        "What was the age of exploration?",
        "Who was Ashoka and why is he remembered?",
        "What was the partition of India?",
        "Explain the significance of the Magna Carta.",
        "What was the Space Race?",
        "Who was Chandragupta Maurya?",
        "What caused the French Revolution?",
        "Explain the significance of the United Nations.",
        "What was the Green Revolution in India?",
        "Who was Subhas Chandra Bose?",
    ],
    "mathematics": [
        "Explain the Pythagorean theorem with an example.",
        "What is calculus and why is it important?",
        "Explain the concept of probability with examples.",
        "What are prime numbers and why do they matter?",
        "Explain the quadratic formula.",
        "What is the Fibonacci sequence?",
        "Explain the concept of logarithms.",
        "What is the difference between permutation and combination?",
        "Explain matrices and their applications.",
        "What is the binomial theorem?",
        "Explain trigonometric ratios (sin, cos, tan).",
        "What is the concept of limits in calculus?",
        "Explain standard deviation and variance.",
        "What are complex numbers?",
        "Explain the concept of sets and Venn diagrams.",
        "What is linear algebra?",
        "Explain integration with an example.",
        "What is the fundamental theorem of arithmetic?",
        "Explain geometric progressions.",
        "What is mathematical induction?",
    ],
    "geography": [
        "What are tectonic plates and how do they move?",
        "Explain the water cycle in detail.",
        "What are the major climate zones of the world?",
        "How are mountains formed?",
        "What causes tsunamis?",
        "Explain the difference between weather and climate.",
        "What are the major river systems of India?",
        "How do volcanoes form and erupt?",
        "What is the ozone layer and why is it important?",
        "Explain the monsoon system in South Asia.",
        "What are ocean currents and how do they affect climate?",
        "Explain the formation of deserts.",
        "What is soil erosion and how can it be prevented?",
        "What are the different types of forests?",
        "Explain the concept of time zones.",
    ],
    "english": [
        "Explain the difference between active and passive voice with examples.",
        "What are the parts of speech in English?",
        "Explain the difference between simile and metaphor.",
        "What is a thesis statement and how to write one?",
        "Explain the rules of subject-verb agreement.",
        "What are common logical fallacies?",
        "Explain the structure of a persuasive essay.",
        "What is the difference between denotation and connotation?",
        "Explain irony and its types with examples.",
        "What are the major literary movements in English literature?",
        "Explain how to write a strong conclusion paragraph.",
        "What is the difference between who and whom?",
        "Explain the concept of narrative point of view.",
        "What are common punctuation rules?",
        "Explain the difference between formal and informal writing.",
    ],
    "general_knowledge": [
        "What is the United Nations and what does it do?",
        "Explain how the internet works.",
        "What is democracy and how does it function?",
        "Explain the concept of supply and demand in economics.",
        "What is climate change and what causes it?",
        "How does the stock market work?",
        "What is artificial intelligence?",
        "Explain the concept of human rights.",
        "What is the difference between renewable and non-renewable energy?",
        "How do computers store and process data?",
        "What is globalization?",
        "Explain the concept of GDP.",
        "What is blockchain technology?",
        "How does the banking system work?",
        "What is sustainable development?",
    ],
    "social_science": [
        "What is the Indian Constitution and its key features?",
        "Explain the three branches of government.",
        "What is federalism?",
        "Explain the concept of fundamental rights in India.",
        "What is socialism vs capitalism?",
        "Explain the caste system in India and its history.",
        "What is secularism?",
        "Explain the concept of poverty line.",
        "What is the role of the judiciary?",
        "Explain the concept of inflation and deflation.",
        "What is the panchayati raj system?",
        "Explain the concept of human development index.",
        "What are non-governmental organizations?",
        "Explain the concept of urbanization.",
        "What is the Right to Information Act?",
    ],
}


def check_ollama():
    try:
        req = urllib.request.Request(f"{OLLAMA_API}/api/tags")
        response = urllib.request.urlopen(req, timeout=5)
        data = json.loads(response.read().decode("utf-8"))
        models = [m["name"] for m in data.get("models", [])]
        return True, models
    except Exception as e:
        return False, str(e)


def list_models():
    ok, result = check_ollama()
    if not ok:
        print(f"  Ollama not running: {result}")
        print(f"  Start Ollama first, then try again.")
        return []
    print(f"\n  Available Ollama models:")
    for m in result:
        print(f"    - {m}")
    if not result:
        print(f"    (none — run: ollama pull llama3)")
    return result


def ask_ollama(model, prompt, temperature=0.7):
    payload = json.dumps({
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 500,
        },
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{OLLAMA_API}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )

    try:
        response = urllib.request.urlopen(req, timeout=120)
        data = json.loads(response.read().decode("utf-8"))
        return data.get("response", "").strip()
    except urllib.error.URLError as e:
        return None
    except Exception as e:
        return None


def generate_qa_pair(model, topic_question):
    prompt = f"""Answer the following question clearly and accurately in 2-3 paragraphs.
Give a thorough educational explanation suitable for a student.

Question: {topic_question}

Answer:"""

    answer = ask_ollama(model, prompt)
    if not answer or len(answer) < 50:
        return None

    return {
        "question": topic_question,
        "answer": answer,
    }


def generate_context_qa(model, topic_question):
    context_prompt = f"""Write a short informative paragraph (100-150 words) about the following topic.
Include key facts and details. Write as if for an encyclopedia.

Topic: {topic_question}

Paragraph:"""

    context = ask_ollama(model, context_prompt, temperature=0.5)
    if not context or len(context) < 50:
        return None

    qa_prompt = f"""Based on the following context, write a clear and accurate answer to the question.

Context: {context}

Question: {topic_question}

Answer:"""

    answer = ask_ollama(model, qa_prompt, temperature=0.7)
    if not answer or len(answer) < 30:
        return None

    return {
        "context": context,
        "question": topic_question,
        "answer": answer,
    }


def main():
    parser = argparse.ArgumentParser(description="Distill knowledge from Ollama models")
    parser.add_argument("--model", default="llama3",
                        help="Ollama model to use as teacher (default: llama3)")
    parser.add_argument("--count", type=int, default=200,
                        help="Total Q&A pairs to generate (default: 200)")
    parser.add_argument("--topics", default=None,
                        help="Comma-separated topics (default: all)")
    parser.add_argument("--list-models", action="store_true",
                        help="List available Ollama models")
    parser.add_argument("--rag-format", action="store_true", default=True,
                        help="Also generate RAG-format data (context+Q+A)")
    args = parser.parse_args()

    if args.list_models:
        list_models()
        return

    print("=" * 60)
    print(f"  Knowledge Distillation from Ollama")
    print("=" * 60)

    ok, models = check_ollama()
    if not ok:
        print(f"\n  ERROR: Ollama is not running!")
        print(f"  1. Install Ollama: https://ollama.com")
        print(f"  2. Pull a model:   ollama pull llama3")
        print(f"  3. Run this again: python distill_from_ollama.py")
        return

    if args.model not in [m.split(":")[0] for m in models] and args.model not in models:
        print(f"\n  Model '{args.model}' not found. Available: {', '.join(models)}")
        print(f"  Pull it first: ollama pull {args.model}")
        return

    print(f"\n  Teacher model: {args.model}")
    print(f"  Target pairs:  {args.count}")

    if args.topics:
        selected_topics = {t.strip(): TOPICS[t.strip()] for t in args.topics.split(",")
                          if t.strip() in TOPICS}
    else:
        selected_topics = TOPICS

    print(f"  Topics: {', '.join(selected_topics.keys())}")

    all_questions = []
    for topic, questions in selected_topics.items():
        for q in questions:
            all_questions.append((topic, q))

    random.shuffle(all_questions)
    if len(all_questions) > args.count:
        all_questions = all_questions[:args.count]

    os.makedirs(DATA_DIR, exist_ok=True)
    qa_pairs = []
    rag_pairs = []
    failed = 0

    print(f"\n  Generating {len(all_questions)} Q&A pairs...\n")
    start_time = time.time()

    for i, (topic, question) in enumerate(all_questions):
        progress = f"[{i + 1}/{len(all_questions)}]"
        short_q = question[:50] + "..." if len(question) > 50 else question
        print(f"  {progress} ({topic}) {short_q}", end="", flush=True)

        pair = generate_qa_pair(args.model, question)
        if pair:
            qa_pairs.append(pair)
            print(f" ✓ ({len(pair['answer'])} chars)")
        else:
            failed += 1
            print(f" ✗ (failed)")
            continue

        if args.rag_format and random.random() < 0.5:
            rag_pair = generate_context_qa(args.model, question)
            if rag_pair:
                rag_pairs.append(rag_pair)

    elapsed = time.time() - start_time

    # Save plain Q&A format
    plain_lines = []
    for pair in qa_pairs:
        plain_lines.append(f"Question: {pair['question']}\nAnswer: {pair['answer']}\n")

    random.shuffle(plain_lines)
    plain_text = "\n".join(plain_lines)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(plain_text)

    # Save RAG format
    if rag_pairs:
        rag_lines = []
        for pair in rag_pairs:
            rag_lines.append(
                f"Context: {pair['context']}\n"
                f"Question: {pair['question']}\n"
                f"Answer: {pair['answer']}\n"
            )
        random.shuffle(rag_lines)
        rag_text = "\n".join(rag_lines)

        with open(RAG_OUTPUT_FILE, "w", encoding="utf-8") as f:
            f.write(rag_text)

    plain_size = len(plain_text) / 1024
    rag_size = len(rag_text) / 1024 if rag_pairs else 0
    total_size = plain_size + rag_size

    print(f"\n{'=' * 60}")
    print(f"  Distillation Complete!")
    print(f"{'=' * 60}")
    print(f"  Teacher model:  {args.model}")
    print(f"  Generated:      {len(qa_pairs)} Q&A pairs ({failed} failed)")
    print(f"  RAG pairs:      {len(rag_pairs)}")
    print(f"  Time:           {elapsed / 60:.1f} minutes")
    print(f"  Plain output:   {OUTPUT_FILE} ({plain_size:.0f} KB)")
    if rag_pairs:
        print(f"  RAG output:     {RAG_OUTPUT_FILE} ({rag_size:.0f} KB)")
    print(f"  Total data:     {total_size:.0f} KB")
    print(f"\nNext steps:")
    print(f"  python run_all.py --resume    # retrain with new data")
    print(f"  python rag_chat.py --rebuild  # rebuild knowledge base with new data")


if __name__ == "__main__":
    main()
