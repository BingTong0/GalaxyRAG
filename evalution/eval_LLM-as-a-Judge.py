#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LLM-as-a-Judge Evaluation.
Subjective evaluation for QA predictions across multiple datasets.
- Uses an OpenAI-compatible endpoint (default from api2.aigcbest.top) and API key loaded from openai_api_key.txt
- Scores 7 dimensions and averages to overall score
- Samples first N items to control cost (default 50)

Usage:
  python eval_LLM-as-a-Judge.py --gold <gold_file> --pred <pred_file> \
      --base-url https://api2.aigcbest.top/v1 --model gpt-4o-mini --sample 50

Original source: https://github.com/LHRLAB/Graph-R1/blob/main/evaluation/eval_g.py
"""
import argparse
import json
import os
import re
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
from openai import OpenAI

METRICS = [
    "comprehensiveness",
    "knowledgeability",
    "correctness",
    "relevance",
    "diversity",
    "logical_coherence",
    "factuality",
]

RUBRICS: Dict[str, Tuple[str, str, str]] = {
    "comprehensiveness": (
        "comprehensiveness",
        "whether the thinking considers all important aspects and is thorough",
        "Scoring Guide (0–10):\n- 10: Extremely thorough, covering all relevant angles and considerations with depth.\n- 8–9: Covers most key aspects clearly and thoughtfully; only minor omissions.\n- 6–7: Covers some important aspects, but lacks depth or overlooks notable areas.\n- 4–5: Touches on a few relevant points, but overall lacks substance or completeness.\n- 1–3: Sparse or shallow treatment of the topic; misses most key aspects.\n- 0: No comprehensiveness at all; completely superficial or irrelevant.",
    ),
    "knowledgeability": (
        "knowledgeability",
        "whether the thinking is rich in insightful, domain-relevant knowledge",
        "Scoring Guide (0–10):\n- 10: Demonstrates exceptional depth and insight with strong domain-specific knowledge.\n- 8–9: Shows clear domain knowledge with good insight; mostly accurate and relevant.\n- 6–7: Displays some understanding, but lacks depth or has notable gaps.\n- 4–5: Limited knowledge shown; understanding is basic or somewhat flawed.\n- 1–3: Poor grasp of relevant knowledge; superficial or mostly incorrect.\n- 0: No evidence of meaningful knowledge.",
    ),
    "correctness": (
        "correctness",
        "whether the reasoning and answer are logically and factually correct",
        "Scoring Guide (0–10):\n- 10: Fully accurate and logically sound; no flaws in reasoning or facts.\n- 8–9: Mostly correct with minor inaccuracies or small logical gaps.\n- 6–7: Partially correct; some key flaws or inconsistencies present.\n- 4–5: Noticeable incorrect reasoning or factual errors throughout.\n- 1–3: Largely incorrect, misleading, or illogical.\n- 0: Entirely wrong or nonsensical.",
    ),
    "relevance": (
        "relevance",
        "whether the reasoning and answer are highly relevant and helpful to the question",
        "Scoring Guide (0–10):\n- 10: Fully focused on the question; highly relevant and helpful.\n- 8–9: Mostly on point; minor digressions but overall useful.\n- 6–7: Generally relevant, but includes distractions or less helpful parts.\n- 4–5: Limited relevance; much of the response is off-topic or unhelpful.\n- 1–3: Barely related to the question or largely unhelpful.\n- 0: Entirely irrelevant.",
    ),
    "diversity": (
        "diversity",
        "whether the reasoning is thought-provoking, offering varied or novel perspectives",
        "Scoring Guide (0–10):\n- 10: Exceptionally rich and original; demonstrates multiple fresh and thought-provoking ideas.\n- 8–9: Contains a few novel angles or interesting perspectives.\n- 6–7: Some variety, but generally safe or conventional.\n- 4–5: Mostly standard thinking; minimal diversity.\n- 1–3: Very predictable or monotonous.\n- 0: No diversity or originality at all.",
    ),
    "logical_coherence": (
        "logical coherence",
        "whether the reasoning is internally consistent, clear, and well-structured",
        "Scoring Guide (0–10):\n- 10: Highly logical, clear, and easy to follow throughout.\n- 8–9: Well-structured with minor lapses in flow or clarity.\n- 6–7: Some structure and logic, but a few confusing or weakly connected parts.\n- 4–5: Often disorganized or unclear; logic is hard to follow.\n- 1–3: Poorly structured and incoherent.\n- 0: Entirely illogical or unreadable.",
    ),
    "factuality": (
        "factuality",
        "whether the reasoning and answer are based on accurate and verifiable facts",
        "Scoring Guide (0–10):\n- 10: All facts are accurate and verifiable.\n- 8–9: Mostly accurate; only minor factual issues.\n- 6–7: Contains some factual inaccuracies or unverified claims.\n- 4–5: Several significant factual errors.\n- 1–3: Mostly false or misleading.\n- 0: Completely fabricated or factually wrong throughout.",
    ),
}


def build_prompt(question: str, answers: List[str], generation: str, metric: str) -> str:
    title, goal, rubric = RUBRICS[metric]
    return (
        f"---Role---\n\n"
        f"You are a helpful assistant evaluating the **{title}** of a generated response.\n\n"
        f"---Question---\n\n{question}\n\n"
        f"---Golden Answers---\n\n{answers}\n\n"
        f"---Evaluation Goal---\n\nEvaluate **{goal}** using a **0–10 integer scale**.\n\n{rubric}\n\n"
        f"Output format as strict JSON: {{\"score\": <0-10 integer>, \"explanation\": \"...\"}}\n\n"
        f"---Generation to be Evaluated---\n\n{generation}\n"
    )


def score_item(client: OpenAI, question: str, answers: List[str], generation: str, model: str) -> Dict[str, Dict[str, float]]:
    def score_metric(metric: str):
        try:
            print(f"  Evaluating {metric}...")
            prompt = build_prompt(question, answers, generation, metric)
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                timeout=60
            )
            content = resp.choices[0].message.content or ""
            m = re.search(r"\{[\s\S]*\}", content)
            obj = json.loads(m.group(0)) if m else {"score": 5, "explanation": "no-json"}
            score = int(obj.get("score", 5))
            print(f"  {metric}: {score}/10")
            return metric, {"score": score / 10.0, "explanation": obj.get("explanation", "")}
        except Exception as e:
            print(f"  {metric}: Error - {str(e)}")
            return metric, {"score": 0.5, "explanation": f"fallback-0.5: {str(e)}"}

    # Sequential evaluation instead of parallel to avoid API limits
    results = []
    for metric in METRICS:
        results.append(score_metric(metric))
    return {m: r for m, r in results}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="open_benchmark/hotpotqa/data/qa.json")
    ap.add_argument("--pred", default="runs/hotpot_batch_all.json")
    ap.add_argument("--base-url", default="https://api2.aigcbest.top/v1")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--sample", type=int, default=50, help="number of items to evaluate (from start). Use 0 for all items.")
    ap.add_argument("--log-file", help="log file path")
    args = ap.parse_args()
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = args.log_file or f"logs/llm_eval_{timestamp}.log"
    os.makedirs("logs", exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Starting LLM-as-a-judge evaluation with model: {args.model}")
    logger.info(f"Gold file: {args.gold}")
    logger.info(f"Prediction file: {args.pred}")
    logger.info(f"Sample size: {args.sample}")
    logger.info(f"Log file: {log_file}")
    
    print(f"Starting evaluation with model: {args.model}")
    print(f"Log file: {log_file}")

    # API key from file (do not echo)
    key_path = "openai_api_key.txt"
    if not os.path.exists(key_path):
        raise SystemExit("openai_api_key.txt not found")
    api_key = open(key_path, "r", encoding="utf-8").read().strip()

    client = OpenAI(base_url=args.base_url, api_key=api_key)

    gold = json.load(open(args.gold, "r", encoding="utf-8"))
    preds_raw = json.load(open(args.pred, "r", encoding="utf-8"))

    pred_map: Dict[str, str] = {}
    if isinstance(preds_raw, dict):
        pred_map = {str(k): str(v) for k, v in preds_raw.items()}
    else:
        for i, it in enumerate(preds_raw):
            qid = it.get("id", it.get("_id", str(i)))
            ans = it.get("generated_answer", it.get("answer", it.get("prediction", "")))
            pred_map[str(qid)] = str(ans)

    items: List[Tuple[str, str, List[str], str]] = []
    for i, it in enumerate(gold):
        qid = str(it.get("_id", it.get("id", str(i))))
        q = it.get("question", "")
        a = [it.get("answer", "")]
        g = pred_map.get(qid, "")
        items.append((qid, q, a, g))

    if args.sample > 0:
        items = items[: args.sample]
    else:
        logger.info(f"Evaluating all {len(items)} items")

    print(f"Loaded {len(items)} items for evaluation")
    print(f"Sample question: {items[0][1][:100]}...")

    per_metric_scores = {m: [] for m in METRICS}
    overall_scores: List[float] = []
    
    # Progress tracking
    progress_file = f"runs/llm_eval_progress_{timestamp}.json"
    completed_items = set()
    
    # Load existing progress if any
    if os.path.exists(progress_file):
        try:
            with open(progress_file, 'r', encoding='utf-8') as f:
                progress_data = json.load(f)
                completed_items = set(progress_data.get('completed_items', []))
                logger.info(f"Resuming evaluation. Found {len(completed_items)} completed items.")
        except:
            logger.info("Could not load progress file, starting fresh.")

    for i, (qid, q, a, g) in enumerate(items):
        if qid in completed_items:
            logger.info(f"Skipping already completed item {i+1}/{len(items)} (ID: {qid})")
            continue
        print(f"\nEvaluating item {i+1}/{len(items)} (ID: {qid})")
        print(f"Question: {q[:100]}...")
        print(f"Gold answer: {a[0]}")
        print(f"Generated answer: {g[:100]}...")
        
        logger.info(f"Evaluating item {i+1}/{len(items)} (ID: {qid})")
        logger.info(f"Question: {q}")
        logger.info(f"Gold answer: {a[0]}")
        logger.info(f"Generated answer: {g}")
        
        sm = score_item(client, q, a, g, args.model)
        overall = float(np.mean([sm[m]["score"] for m in METRICS]))
        overall_scores.append(overall)
        print(f"Overall score: {overall:.3f}")
        
        logger.info(f"Overall score: {overall:.3f}")
        for m in METRICS:
            score = sm[m]["score"]
            explanation = sm[m]["explanation"]
            per_metric_scores[m].append(score)
            logger.info(f"{m}: {score:.3f} - {explanation}")
        
        # Save progress
        completed_items.add(qid)
        progress_data = {
            'completed_items': list(completed_items),
            'current_item': i + 1,
            'total_items': len(items),
            'timestamp': datetime.now().isoformat()
        }
        with open(progress_file, 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, ensure_ascii=False, indent=2)
        
        logger.info("=" * 80)

    out = {
        "count_evaluated": len(items),
        "overall_mean": round(float(np.mean(overall_scores)), 4) if overall_scores else 0.0,
        "per_metric_mean": {m: round(float(np.mean(v)), 4) if v else 0.0 for m, v in per_metric_scores.items()},
        "evaluation_details": {
            "model": args.model,
            "gold_file": args.gold,
            "pred_file": args.pred,
            "timestamp": timestamp,
            "log_file": log_file
        }
    }
    
    # Save results to file
    result_file = f"runs/llm_eval_{timestamp}_{os.path.basename(args.pred).replace('.json', '')}.json"
    with open(result_file, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Evaluation completed. Results saved to: {result_file}")
    logger.info(f"Final results: {json.dumps(out, ensure_ascii=False, indent=2)}")
    
    print(f"\nEvaluation completed. Results saved to: {result_file}")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

