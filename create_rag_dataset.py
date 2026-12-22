"""
Generate RAG-format training data.

Teaches the model to read context and answer questions from it.
Format: Context: <passage> Question: <question> Answer: <answer>

This is critical — without RAG-format training data, the model won't
know how to use retrieved context at inference time.
"""

import os
import random

DATA_DIR = "data"
OUTPUT = os.path.join(DATA_DIR, "rag_training.txt")

RAG_QA_PAIRS = [
    # Science with context
    {
        "context": "Photosynthesis is the process by which green plants convert sunlight into chemical energy. Plants use chlorophyll in their leaves to absorb light energy, which drives the reaction of carbon dioxide and water to produce glucose and oxygen. The overall equation is 6CO2 + 6H2O + light energy → C6H12O6 + 6O2.",
        "question": "What is the equation of photosynthesis?",
        "answer": "The equation of photosynthesis is 6CO2 + 6H2O + light energy → C6H12O6 + 6O2. Plants use chlorophyll to absorb sunlight, combining carbon dioxide and water to produce glucose and oxygen."
    },
    {
        "context": "Isaac Newton formulated three laws of motion. The first law states that an object at rest stays at rest unless acted upon by a force. The second law states F=ma, meaning force equals mass times acceleration. The third law states that for every action, there is an equal and opposite reaction.",
        "question": "What is Newton's second law?",
        "answer": "Newton's second law states that F=ma, meaning the force acting on an object equals its mass multiplied by its acceleration. Greater force produces greater acceleration, and heavier objects need more force to accelerate."
    },
    {
        "context": "The water cycle describes how water moves through Earth's systems. Water evaporates from oceans and lakes, rises as water vapor, condenses into clouds, and falls back as precipitation (rain, snow, sleet). It then flows through rivers back to the ocean or seeps into groundwater, completing the cycle.",
        "question": "How does the water cycle work?",
        "answer": "The water cycle begins with evaporation from oceans and lakes. Water vapor rises, condenses into clouds, and falls as precipitation. The water then flows through rivers back to oceans or seeps into groundwater, continuously repeating this cycle."
    },
    {
        "context": "DNA (deoxyribonucleic acid) is a molecule that carries genetic instructions for all living organisms. It has a double helix structure discovered by Watson and Crick in 1953. DNA is made of nucleotides containing a sugar, phosphate group, and one of four bases: adenine (A), thymine (T), guanine (G), and cytosine (C). A pairs with T, and G pairs with C.",
        "question": "What are the four bases of DNA?",
        "answer": "The four bases of DNA are adenine (A), thymine (T), guanine (G), and cytosine (C). They form specific pairs: adenine pairs with thymine, and guanine pairs with cytosine. These base pairs form the rungs of DNA's double helix structure."
    },
    {
        "context": "The periodic table organizes chemical elements by atomic number. Dmitri Mendeleev created the first widely recognized version in 1869. Elements in the same column (group) have similar chemical properties. The table has 18 groups and 7 periods. Groups include alkali metals (Group 1), halogens (Group 17), and noble gases (Group 18).",
        "question": "Who created the periodic table?",
        "answer": "Dmitri Mendeleev created the first widely recognized periodic table in 1869. He organized elements by atomic number and predicted properties of undiscovered elements. The modern table has 18 groups and 7 periods, with elements in the same group sharing similar chemical properties."
    },
    # History with context
    {
        "context": "The French Revolution began in 1789 when the people of France overthrew the monarchy. Key events include the storming of the Bastille on July 14, 1789, the Declaration of the Rights of Man and Citizen, and the Reign of Terror led by Robespierre. The revolution ended the feudal system and established principles of liberty, equality, and fraternity.",
        "question": "When did the French Revolution begin?",
        "answer": "The French Revolution began in 1789. It started with the storming of the Bastille on July 14, 1789, and led to the overthrow of the monarchy, the end of feudalism, and the establishment of principles of liberty, equality, and fraternity."
    },
    {
        "context": "Mahatma Gandhi led India's independence movement through nonviolent civil disobedience. Key events include the Salt March of 1930, where Gandhi walked 240 miles to the sea to make salt, defying British salt taxes. The Quit India Movement of 1942 demanded an end to British rule. India gained independence on August 15, 1947.",
        "question": "What was the Salt March?",
        "answer": "The Salt March of 1930 was a nonviolent protest led by Mahatma Gandhi. He walked 240 miles to the Arabian Sea to make salt, defying the British salt tax. This act of civil disobedience became a turning point in India's independence movement."
    },
    {
        "context": "World War II lasted from 1939 to 1945 and involved most of the world's nations. The Allied Powers (US, UK, Soviet Union, China) fought against the Axis Powers (Germany, Italy, Japan). The war began with Germany's invasion of Poland and ended with the atomic bombings of Hiroshima and Nagasaki. An estimated 70-85 million people died.",
        "question": "How long did World War II last?",
        "answer": "World War II lasted six years, from 1939 to 1945. It began with Germany's invasion of Poland and ended after the atomic bombings of Hiroshima and Nagasaki. It was the deadliest conflict in human history, with an estimated 70-85 million casualties."
    },
    # Mathematics with context
    {
        "context": "The Pythagorean theorem states that in a right triangle, the square of the hypotenuse equals the sum of squares of the other two sides: a² + b² = c². This theorem is named after the Greek mathematician Pythagoras. It is fundamental to geometry and has applications in architecture, navigation, and physics.",
        "question": "What is the Pythagorean theorem?",
        "answer": "The Pythagorean theorem states that in a right triangle, the square of the hypotenuse (longest side) equals the sum of squares of the other two sides: a² + b² = c². Named after the Greek mathematician Pythagoras, it is fundamental to geometry, architecture, and navigation."
    },
    {
        "context": "Calculus was independently developed by Isaac Newton and Gottfried Leibniz in the late 17th century. Differential calculus deals with rates of change and slopes of curves. Integral calculus deals with areas under curves and accumulation. The fundamental theorem of calculus connects differentiation and integration.",
        "question": "Who invented calculus?",
        "answer": "Calculus was independently developed by Isaac Newton and Gottfried Leibniz in the late 17th century. Newton focused on physics applications while Leibniz developed the notation we use today. Calculus has two branches: differential (rates of change) and integral (areas under curves)."
    },
    # Geography with context
    {
        "context": "India is the seventh-largest country by area and the most populous country in the world. It has 28 states and 8 union territories. The capital is New Delhi. Major rivers include the Ganges, Yamuna, Brahmaputra, and Godavari. The Himalayas form India's northern border, and the country is surrounded by the Indian Ocean, Arabian Sea, and Bay of Bengal.",
        "question": "How many states does India have?",
        "answer": "India has 28 states and 8 union territories. It is the seventh-largest country by area and the most populous in the world. The capital is New Delhi, with the Himalayas in the north and the Indian Ocean to the south."
    },
    {
        "context": "The Amazon Rainforest is the world's largest tropical rainforest, covering about 5.5 million square kilometers across nine South American countries. It produces about 20% of the world's oxygen and contains 10% of all species on Earth. The Amazon River, which flows through it, is the second-longest river in the world at about 6,400 km.",
        "question": "How much oxygen does the Amazon Rainforest produce?",
        "answer": "The Amazon Rainforest produces about 20% of the world's oxygen. It is the world's largest tropical rainforest, covering 5.5 million square kilometers across nine South American countries. It contains 10% of all species on Earth and is traversed by the Amazon River."
    },
    # Literature with context
    {
        "context": "William Shakespeare (1564-1616) was an English playwright and poet, widely regarded as the greatest writer in the English language. He wrote approximately 39 plays, 154 sonnets, and several longer poems. His major works include Hamlet, Macbeth, Romeo and Juliet, Othello, and A Midsummer Night's Dream. He performed at the Globe Theatre in London.",
        "question": "How many plays did Shakespeare write?",
        "answer": "William Shakespeare wrote approximately 39 plays, along with 154 sonnets and several longer poems. His major works include Hamlet, Macbeth, Romeo and Juliet, and Othello. He is widely regarded as the greatest writer in the English language."
    },
    # Technology with context
    {
        "context": "suryaLLM is a language model built from scratch by Surya Pratap. It uses a LLaMA-style transformer architecture with RMSNorm, Rotary Position Embeddings, and SwiGLU activation. The model is trained on educational and general knowledge data and can be run locally through Ollama. It features RAG (Retrieval-Augmented Generation) for improved accuracy.",
        "question": "What is suryaLLM?",
        "answer": "suryaLLM is a language model built from scratch by Surya Pratap. It uses a LLaMA-style transformer architecture and is trained on educational and general knowledge data. It features RAG for improved accuracy and can run locally through Ollama."
    },
    {
        "context": "Surya Pratap is the creator of suryaLLM. He works at MAIR Group and founded TechBulls. suryaLLM was built entirely from scratch in PyTorch for learning purposes, implementing every component from tokenizer to transformer architecture to GGUF export. The project is hosted on GitHub under the TechBulls1996 organization.",
        "question": "Who created suryaLLM?",
        "answer": "Surya Pratap created suryaLLM. He works at MAIR Group and founded TechBulls. The model was built entirely from scratch in PyTorch, implementing everything from the BPE tokenizer to the transformer architecture to GGUF export for Ollama."
    },
    # Economics with context
    {
        "context": "Inflation is the rate at which the general price level of goods and services rises over time, reducing purchasing power. Central banks, like the Reserve Bank of India (RBI) or the Federal Reserve (US), use monetary policy to control inflation. Tools include adjusting interest rates, open market operations, and reserve requirements. Moderate inflation (2-3%) is considered healthy for economic growth.",
        "question": "What is inflation?",
        "answer": "Inflation is the rate at which prices of goods and services rise over time, reducing the purchasing power of money. Central banks control inflation through monetary policy, including adjusting interest rates. Moderate inflation of 2-3% is considered healthy for economic growth."
    },
    {
        "context": "GDP (Gross Domestic Product) measures the total value of all goods and services produced within a country in a specific time period. It is the primary indicator of a country's economic health. GDP can be measured by the expenditure approach (C + I + G + NX), where C is consumption, I is investment, G is government spending, and NX is net exports.",
        "question": "What is GDP?",
        "answer": "GDP (Gross Domestic Product) measures the total value of all goods and services produced within a country in a given period. It is calculated as C + I + G + NX (consumption + investment + government spending + net exports) and is the primary indicator of economic health."
    },
    # Additional context-based QA
    {
        "context": "The human heart is a muscular organ that pumps blood throughout the body. It has four chambers: two atria (upper) and two ventricles (lower). The right side pumps blood to the lungs for oxygenation, while the left side pumps oxygenated blood to the rest of the body. An average adult heart beats about 60-100 times per minute.",
        "question": "How many chambers does the heart have?",
        "answer": "The human heart has four chambers: two atria (upper chambers) and two ventricles (lower chambers). The right side pumps blood to the lungs, while the left side pumps oxygenated blood to the body. A healthy adult heart beats 60-100 times per minute."
    },
    {
        "context": "The solar system consists of the Sun and everything that orbits it. There are eight planets: Mercury, Venus, Earth, Mars (terrestrial), Jupiter, Saturn (gas giants), Uranus, and Neptune (ice giants). Pluto was reclassified as a dwarf planet in 2006. The Sun contains 99.86% of the solar system's mass.",
        "question": "How many planets are in the solar system?",
        "answer": "There are eight planets in the solar system: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune. The first four are terrestrial (rocky) planets, while the outer four are gas or ice giants. Pluto was reclassified as a dwarf planet in 2006."
    },
    {
        "context": "Machine learning is a subset of artificial intelligence where systems learn from data without being explicitly programmed. Types include supervised learning (labeled data), unsupervised learning (finding patterns), and reinforcement learning (learning from rewards). Common algorithms include linear regression, decision trees, neural networks, and support vector machines.",
        "question": "What are the types of machine learning?",
        "answer": "The three main types of machine learning are supervised learning (uses labeled data to make predictions), unsupervised learning (finds hidden patterns in unlabeled data), and reinforcement learning (learns through trial and error with rewards). Common algorithms include neural networks, decision trees, and linear regression."
    },
    {
        "context": "The Constitution of India was adopted on November 26, 1949, and came into effect on January 26, 1950. It is the longest written constitution of any sovereign country. Dr. B.R. Ambedkar was the chairman of the drafting committee. The Constitution has a Preamble, 470 articles in 25 parts, and 12 schedules. It establishes India as a sovereign, socialist, secular, democratic republic.",
        "question": "Who drafted the Indian Constitution?",
        "answer": "The Indian Constitution was drafted under the chairmanship of Dr. B.R. Ambedkar. It was adopted on November 26, 1949, and came into effect on January 26, 1950. It is the longest written constitution of any sovereign country, with 470 articles, 25 parts, and 12 schedules."
    },
]

# Pairs that teach the model to say "I don't know" when context doesn't match
NO_CONTEXT_PAIRS = [
    {
        "context": "The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It was constructed from 1887 to 1889 as the centerpiece of the 1889 World's Fair. The tower is 330 meters tall and was the tallest man-made structure until 1930.",
        "question": "What is the speed of light?",
        "answer": "I don't have specific information about the speed of light in the given context. However, the speed of light in a vacuum is approximately 299,792,458 meters per second, or about 3 × 10^8 m/s."
    },
    {
        "context": "Python is a high-level programming language created by Guido van Rossum. It emphasizes code readability with significant whitespace and supports multiple programming paradigms.",
        "question": "What is the capital of Japan?",
        "answer": "The given context is about Python programming, not geography. However, the capital of Japan is Tokyo, which is the most populous metropolitan area in the world."
    },
]


def format_rag_example(context, question, answer):
    return f"Context: {context}\nQuestion: {question}\nAnswer: {answer}\n"


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    examples = []

    for pair in RAG_QA_PAIRS:
        examples.append(format_rag_example(pair["context"], pair["question"], pair["answer"]))

    for pair in NO_CONTEXT_PAIRS:
        examples.append(format_rag_example(pair["context"], pair["question"], pair["answer"]))

    # Also add plain Q&A format so model works without RAG too
    for pair in RAG_QA_PAIRS:
        examples.append(f"Question: {pair['question']}\nAnswer: {pair['answer']}\n")

    all_text = []
    for rep in range(6):
        random.seed(rep + 100)
        shuffled = examples.copy()
        random.shuffle(shuffled)
        all_text.extend(shuffled)

    output = "\n".join(all_text)

    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(output)

    size_kb = len(output) / 1024
    print(f"\nRAG Training Dataset:")
    print(f"  Context Q&A pairs: {len(RAG_QA_PAIRS)}")
    print(f"  No-context pairs: {len(NO_CONTEXT_PAIRS)}")
    print(f"  Total examples: {len(examples)} (with both RAG and plain format)")
    print(f"  Repetitions: 6x with shuffling")
    print(f"  Output: {OUTPUT} ({size_kb:.0f} KB)")
    print(f"  Done!")


if __name__ == "__main__":
    main()
