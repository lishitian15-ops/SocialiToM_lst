"""
Parallel pilot generation for SocialiToM + GPT quality judge.

Outputs:
  accepted.jsonl       full generated items whose quality.accept is true
  rejected.jsonl       full generated items rejected by QC or failed generation
  grpo_train.jsonl     GRPO records exported from accepted items
  summary.json         accept rate, difficulty distribution, issue counts
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from social_tom.pipeline.llm_client import OpenAICompatibleLLM, load_env
from social_tom.pipeline.output_adapter import SocialToMOutputAdapter
from social_tom.pipeline.pipeline import generate_story


DEFAULT_TASK_TYPES = [
    "faux_pas",
    "hinting",
    "scalar_implicature",
    "strange_story",
    "persuasion",
    "emotion_attribution",
    "social_consequence",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small parallel SocialiToM QC pilot.")
    parser.add_argument("--task-types", nargs="+", default=DEFAULT_TASK_TYPES)
    parser.add_argument("--difficulty", nargs="+", default=["medium"], choices=["easy", "medium", "hard"])
    parser.add_argument("--per-task", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--out-dir", default="pilot_outputs/socialitom_pilot")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--no-llm-judge", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-tokens", type=int, default=1200)
    return parser.parse_args()


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def make_jobs(args: argparse.Namespace) -> List[Dict[str, Any]]:
    jobs = []
    seed = args.seed_start
    for task_type in args.task_types:
        for idx in range(args.per_task):
            difficulty = args.difficulty[idx % len(args.difficulty)]
            jobs.append(
                {
                    "job_id": f"{task_type}_{idx:04d}",
                    "task_type": task_type,
                    "difficulty": difficulty,
                    "seed": seed,
                }
            )
            seed += 1
    return jobs


def generate_one(job: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    client = OpenAICompatibleLLM.from_env(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )
    adapter = SocialToMOutputAdapter()
    started = time.time()

    try:
        result = generate_story(
            task_type=job["task_type"],
            difficulty=job["difficulty"],
            seed=job["seed"],
            llm_client=client,
            judge=True,
            judge_with_llm=not args.no_llm_judge,
        )
        grpo_records = adapter.to_grpo_records(result, seed=job["seed"])
        quality = result.get("quality", {})
        status = "accepted" if quality.get("accept") else "rejected"

        return {
            "status": status,
            "job": job,
            "elapsed_sec": round(time.time() - started, 3),
            "item": result,
            "grpo_records": grpo_records,
        }
    except Exception as exc:
        return {
            "status": "failed",
            "job": job,
            "elapsed_sec": round(time.time() - started, 3),
            "error": repr(exc),
            "item": None,
            "grpo_records": [],
        }


def compact_item(row: Dict[str, Any]) -> Dict[str, Any]:
    item = row.get("item") or {}
    quality = item.get("quality") or {}
    return {
        "job": row.get("job"),
        "status": row.get("status"),
        "elapsed_sec": row.get("elapsed_sec"),
        "error": row.get("error"),
        "story_text": item.get("story_text"),
        "questions": item.get("questions"),
        "GT_answers": item.get("GT_answers"),
        "CoT": item.get("CoT"),
        "metadata": item.get("metadata"),
        "quality": quality,
        "grpo_record_count": len(row.get("grpo_records") or []),
    }


def build_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    status_counts = Counter(row["status"] for row in rows)
    by_task = defaultdict(Counter)
    difficulty_counts = Counter()
    issue_counts = Counter()
    score_sums = defaultdict(float)
    score_counts = Counter()
    elapsed = []

    for row in rows:
        job = row.get("job") or {}
        by_task[job.get("task_type", "unknown")][row["status"]] += 1
        elapsed.append(float(row.get("elapsed_sec") or 0))

        item = row.get("item") or {}
        quality = item.get("quality") or {}
        if quality:
            difficulty = quality.get("difficulty")
            if difficulty is not None:
                difficulty_counts[str(difficulty)] += 1
            for issue in quality.get("critical_issues") or []:
                issue_counts[str(issue)] += 1
            for key, value in (quality.get("scores") or {}).items():
                try:
                    score_sums[key] += float(value)
                    score_counts[key] += 1
                except (TypeError, ValueError):
                    pass

    accepted = status_counts.get("accepted", 0)
    total = len(rows)
    return {
        "total_jobs": total,
        "status_counts": dict(status_counts),
        "accept_rate": accepted / total if total else 0.0,
        "by_task": {task: dict(counts) for task, counts in sorted(by_task.items())},
        "difficulty_distribution": dict(sorted(difficulty_counts.items(), key=lambda x: int(x[0]))),
        "top_critical_issues": issue_counts.most_common(20),
        "average_scores": {
            key: round(score_sums[key] / score_counts[key], 3)
            for key in sorted(score_sums)
            if score_counts[key]
        },
        "elapsed_sec": {
            "total_wall_sum": round(sum(elapsed), 3),
            "avg_per_job": round(sum(elapsed) / len(elapsed), 3) if elapsed else 0,
            "max_per_job": round(max(elapsed), 3) if elapsed else 0,
        },
    }


def main() -> None:
    args = parse_args()
    env_path = load_env(args.env_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = make_jobs(args)
    print(f"Loaded env file: {env_path or 'environment only'}")
    print(f"Jobs: {len(jobs)} | workers: {args.workers} | llm_judge: {not args.no_llm_judge}")
    print(f"Output: {out_dir.resolve()}")

    accepted_rows: List[Dict[str, Any]] = []
    rejected_rows: List[Dict[str, Any]] = []
    grpo_rows: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(generate_one, job, args) for job in jobs]
        for completed, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            all_rows.append(row)
            compact = compact_item(row)

            if row["status"] == "accepted":
                accepted_rows.append(compact)
                grpo_rows.extend(row.get("grpo_records") or [])
                append_jsonl(out_dir / "accepted.jsonl", [compact])
                append_jsonl(out_dir / "grpo_train.jsonl", row.get("grpo_records") or [])
            else:
                rejected_rows.append(compact)
                append_jsonl(out_dir / "rejected.jsonl", [compact])

            job = row.get("job", {})
            print(
                f"[{completed}/{len(jobs)}] {row['status']} "
                f"{job.get('task_type')} seed={job.get('seed')} "
                f"grpo={len(row.get('grpo_records') or [])}",
                flush=True,
            )

    summary = build_summary(all_rows)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Rewrite complete files once at the end in case a previous run left old rows.
    write_jsonl(out_dir / "accepted.jsonl", accepted_rows)
    write_jsonl(out_dir / "rejected.jsonl", rejected_rows)
    write_jsonl(out_dir / "grpo_train.jsonl", grpo_rows)

    print()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
