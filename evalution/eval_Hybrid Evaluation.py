#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hybrid Evaluation.
Simple answer matching evaluation using LLM as judge.
Compares gold_answer and generated_answer and categorizes the match quality.

Usage:
  python eval_Hybrid\ Evaluation.py --input <input_file> --output <output_file>
"""
import argparse
import json
import os
from openai import OpenAI


EVALUATION_PROMPT = """You are a STRICT evaluator comparing a generated answer to the gold standard answer.

Question: {question}

Gold Answer: {gold_answer}
Generated Answer: {generated_answer}

Classify the match quality into ONE of these categories. Be STRICT and PRECISE:

(a) Completely Wrong - The generated answer is entirely incorrect or unrelated to the gold answer
(b) Partially Correct - A small portion (less than 50%) of the answer is correct
(c) Mostly Correct - A large portion (more than 50%) of the answer is correct but has notable errors or differences
(d) Semantically Correct - The core meaning/answer is correct but expressed differently (paraphrased, more/less detail, but no factual errors)
(e) Exact Match - ONLY for answers that are essentially identical (ignoring only case/whitespace differences). Even minor spelling errors, typos, or character differences should NOT be rated as (e).

IMPORTANT:
- Be STRICT with category (e): spelling differences, typos, extra characters = NOT exact match
- Category (e) is ONLY for truly identical answers (case/whitespace ignored)
- Any meaningful character difference should be at most (d) or lower

Return ONLY a single letter (a, b, c, d, or e) without any explanation."""


def normalize_answer(answer):
    """Normalize answer for comparison."""
    return answer.strip().lower()


def is_exact_match(gold_answer, generated_answer):
    """Check if answers are exact match (ignoring case and whitespace)."""
    return normalize_answer(gold_answer) == normalize_answer(generated_answer)


def evaluate_answer_pair(client, question, gold_answer, generated_answer, model):
    """Evaluate a single gold-generated answer pair."""
    # First check for exact match without calling LLM
    if is_exact_match(gold_answer, generated_answer):
        return 'e'

    try:
        prompt = EVALUATION_PROMPT.format(
            question=question,
            gold_answer=gold_answer,
            generated_answer=generated_answer
        )

        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            timeout=60
        )

        content = resp.choices[0].message.content.strip().lower()

        # Extract single letter response
        if 'a' in content and content.index('a') < 5:
            return 'a'
        elif 'b' in content and content.index('b') < 5:
            return 'b'
        elif 'c' in content and content.index('c') < 5:
            return 'c'
        elif 'd' in content and content.index('d') < 5:
            return 'd'
        elif 'e' in content and content.index('e') < 5:
            return 'e'
        else:
            # Default to 'a' if unable to parse
            return 'a'
    except Exception as e:
        print(f"Error during evaluation: {e}")
        return 'a'  # Default to worst case on error


def score_category(category):
    """Convert category to numerical score."""
    scores = {
        'a': 0.0,
        'b': 0.25,
        'c': 0.5,
        'd': 0.75,
        'e': 1.0
    }
    return scores.get(category, 0.0)


def main():
    ap = argparse.ArgumentParser(description="Simple answer match evaluation")
    ap.add_argument("--input", required=True, help="Input JSON file with gold_answer and generated_answer")
    ap.add_argument("--output", required=True, help="Output text file for results")
    ap.add_argument("--base-url", default="https://api2.aigcbest.top/v1", help="API base URL")
    ap.add_argument("--model", default="gpt-4o-mini", help="Model name")
    ap.add_argument("--sample", type=int, default=0, help="Number of samples to evaluate (0 for all)")
    args = ap.parse_args()

    # Load API key
    key_path = "openai_api_key.txt"
    if not os.path.exists(key_path):
        # Try to load from api_config.json
        if os.path.exists("api_config.json"):
            config = json.load(open("api_config.json", "r", encoding="utf-8"))
            api_key = config.get("api_key", "")
        else:
            raise SystemExit("Neither openai_api_key.txt nor api_config.json found")
    else:
        api_key = open(key_path, "r", encoding="utf-8").read().strip()

    client = OpenAI(base_url=args.base_url, api_key=api_key)

    # Load data
    data = json.load(open(args.input, "r", encoding="utf-8"))

    if args.sample > 0:
        data = data[:args.sample]

    print(f"Evaluating {len(data)} samples...")

    results = []
    total_score = 0.0
    category_counts = {'a': 0, 'b': 0, 'c': 0, 'd': 0, 'e': 0}

    with open(args.output, "w", encoding="utf-8") as f:
        f.write("Answer Match Evaluation Results\n")
        f.write("=" * 80 + "\n\n")

        for i, item in enumerate(data, 1):
            gold = item.get("gold_answer", "")
            generated = item.get("generated_answer", "")
            question = item.get("question", "")
            qid = item.get("_id", item.get("id", str(i)))

            print(f"Evaluating {i}/{len(data)} (ID: {qid})")

            category = evaluate_answer_pair(client, question, gold, generated, args.model)
            score = score_category(category)

            total_score += score
            category_counts[category] += 1

            # Write to output file
            f.write(f"Sample {i} (ID: {qid})\n")
            f.write(f"Question: {question}\n")
            f.write(f"Gold Answer: {gold}\n")
            f.write(f"Generated Answer: {generated}\n")
            f.write(f"Judgment: ({category}) - Score: {score}\n")
            f.write("-" * 80 + "\n\n")

            results.append({
                "id": qid,
                "gold_answer": gold,
                "generated_answer": generated,
                "category": category,
                "score": score
            })

            print(f"  Category: ({category}) - Score: {score}")

        # Calculate and write summary
        avg_score = total_score / len(data) if data else 0.0

        f.write("\n" + "=" * 80 + "\n")
        f.write("SUMMARY\n")
        f.write("=" * 80 + "\n")
        f.write(f"Total Samples: {len(data)}\n")
        f.write(f"Average Score: {avg_score:.4f}\n\n")
        f.write("Category Distribution:\n")
        f.write(f"  (a) Completely Wrong: {category_counts['a']} ({category_counts['a']/len(data)*100:.1f}%)\n")
        f.write(f"  (b) Partially Correct: {category_counts['b']} ({category_counts['b']/len(data)*100:.1f}%)\n")
        f.write(f"  (c) Mostly Correct: {category_counts['c']} ({category_counts['c']/len(data)*100:.1f}%)\n")
        f.write(f"  (d) Semantically Correct: {category_counts['d']} ({category_counts['d']/len(data)*100:.1f}%)\n")
        f.write(f"  (e) Exact Match: {category_counts['e']} ({category_counts['e']/len(data)*100:.1f}%)\n")

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print(f"Total Samples: {len(data)}")
    print(f"Average Score: {avg_score:.4f}")
    print("\nCategory Distribution:")
    print(f"  (a) Completely Wrong: {category_counts['a']} ({category_counts['a']/len(data)*100:.1f}%)")
    print(f"  (b) Partially Correct: {category_counts['b']} ({category_counts['b']/len(data)*100:.1f}%)")
    print(f"  (c) Mostly Correct: {category_counts['c']} ({category_counts['c']/len(data)*100:.1f}%)")
    print(f"  (d) Semantically Correct: {category_counts['d']} ({category_counts['d']/len(data)*100:.1f}%)")
    print(f"  (e) Exact Match: {category_counts['e']} ({category_counts['e']/len(data)*100:.1f}%)")
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
