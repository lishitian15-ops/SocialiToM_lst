"""
Evaluate SocialiToM rows with Qwen pass@k.

The input can be either:
  - accepted.jsonl produced by batch_pilot_generate.py, or
  - grpo_train.jsonl produced by the GRPO export.

The output keeps the input rows and adds:
  qwen_eval.acc
  qwen_eval.pass_at_k
  qwen_eval.question_results

This supports DashScope compatible mode via QWEN_* env vars and local vLLM via
OpenAI-compatible /v1 endpoints. It also exports per-attempt thinking traces
and adds acc@1 / majority-vote metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from social_tom.pipeline.llm_client import OpenAICompatibleLLM, load_env
from social_tom.pipeline.output_adapter import SocialToMOutputAdapter


OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

OPEN_QA_TEMPLATE = """You are answering a question about a story.

Story:
{story}

Question:
{question}

Answer the question directly.
Return only the answer text."""

CHOICE_QA_TEMPLATE = """You are answering a question about a story.

Story:
{story}

Question:
{question}

Options:
{options_block}

{answer_instruction}
Return only the answer."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Qwen pass@k on SocialiToM rows.")
    parser.add_argument("--input", required=True, help="Path to accepted.jsonl or grpo_train.jsonl")
    parser.add_argument("--output", default=None, help="Path to write evaluated JSONL")
    parser.add_argument("--question-output", default=None, help="Path to write question-level Qwen results JSONL")
    parser.add_argument("--thinking-output", default=None, help="Path to write per-attempt thinking JSONL")
    parser.add_argument("--summary", default=None, help="Path to write qwen_summary.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--mode", choices=["choice", "open"], default="choice")
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--api-key-env", default="QWEN_API_KEY")
    parser.add_argument("--base-url-env", default="QWEN_BASE_URL")
    parser.add_argument("--model-env", default="QWEN_MODEL")
    parser.add_argument("--model", default="Qwen3-8B")
    parser.add_argument("--allow-empty-api-key", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=2048,
        help="Maximum completion tokens per attempt; increase this for thinking models.",
    )
    parser.add_argument("--timeout", type=int, default=120)
    return parser.parse_args()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_choice_prompt(story: str, question: Dict[str, Any], options: List[str]) -> str:
    letters = OPTION_LETTERS[: len(options)]
    options_block = "\n".join(f"{letter}. {option}" for letter, option in zip(letters, options))
    answer_instruction = f"Choose exactly one option. Return only the uppercase letter ({', '.join(letters)})."
    return CHOICE_QA_TEMPLATE.format(
        story=story,
        question=question.get("question", ""),
        options_block=options_block,
        answer_instruction=answer_instruction,
    )


def build_open_prompt(story: str, question: Dict[str, Any]) -> str:
    return OPEN_QA_TEMPLATE.format(
        story=story,
        question=question.get("question", ""),
    )


def normalize_text(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = re.sub(r"^['\"]|['\"]$", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[。.!?]+$", "", text)
    return text


def extract_choice(raw: str, valid_letters: str) -> str:
    text = (raw or "").strip()
    try:
        obj = extract_json_object(text)
        for key in ["answer", "label", "choice", "selected_option_label"]:
            if key in obj:
                text = str(obj[key]).strip()
                break
    except Exception:
        pass
    for pattern in (
        r'"answer"\s*:\s*"([A-Z])"',
        r"(?:answer|option|label)\s*[:=]\s*([A-Z])",
    ):
        match = re.search(pattern, text, re.IGNORECASE)
        if match and match.group(1).upper() in valid_letters:
            return match.group(1).upper()
    match = re.search(r"\b([A-Z])\b", text.upper())
    if match and match.group(1) in valid_letters:
        return match.group(1)
    stripped = text.strip().upper()
    return stripped if stripped in valid_letters else ""


def split_thinking_and_final_answer(raw: str) -> tuple[str, str]:
    text = (raw or "").strip()
    if not text:
        return "", ""

    lower = text.lower()
    open_idx = lower.find("<think>")
    close_idx = lower.rfind("</think>")
    if open_idx >= 0 and close_idx > open_idx:
        thinking = text[open_idx + len("<think>") : close_idx].strip()
        final_answer = text[close_idx + len("</think>") :].strip()
        return thinking, final_answer
    if open_idx >= 0:
        thinking = text[open_idx + len("<think>") :].strip()
        return thinking, ""
    return "", text


def extract_json_object(text: str) -> Dict[str, Any]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no json object")
    obj = json.loads(cleaned[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("json is not object")
    return obj


def parse_option_list(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item or "").strip()]
    text = str(raw or "").strip()
    if not text:
        return []
    matches = re.findall(r"(?:^|\s)([A-Z])\.\s*(.*?)(?=\s+[A-Z]\.\s*|$)", text)
    if matches:
        return [option.strip() for _, option in matches if option.strip()]
    return [part.strip() for part in re.split(r"\s*\n+\s*|\s{2,}", text) if part.strip()]


def _difficulty_sort_key(value: Any) -> tuple[int, str]:
    try:
        return (0, f"{int(value):04d}")
    except (TypeError, ValueError):
        return (1, str(value))


def _row_context(row: Dict[str, Any]) -> Dict[str, Any]:
    job = row.get("job") or {}
    metadata = row.get("metadata") or {}
    extra = metadata.get("extra_info") or {}
    quality = row.get("quality") or {}

    task_type = (
        job.get("task_type")
        or extra.get("task_type")
        or metadata.get("task_type")
        or row.get("task_type")
        or "unknown"
    )
    difficulty = (
        quality.get("difficulty")
        if isinstance(quality, dict) and quality.get("difficulty") is not None
        else extra.get("qc_difficulty")
        if extra.get("qc_difficulty") is not None
        else job.get("difficulty")
        if job.get("difficulty") is not None
        else metadata.get("difficulty")
    )
    seed = job.get("seed")
    if seed is None:
        seed = extra.get("seed")
    if seed is None:
        seed = row.get("seed")

    job_id = (
        job.get("job_id")
        or extra.get("id")
        or row.get("job_id")
        or row.get("grpo_id")
        or "unknown_job"
    )

    story = row.get("story_text") or metadata.get("story") or row.get("story") or row.get("context") or ""
    question = metadata.get("question") or row.get("question") or ""

    return {
        "job": job,
        "metadata": metadata,
        "extra": extra,
        "quality": quality,
        "task_type": task_type,
        "difficulty": difficulty,
        "seed": seed,
        "job_id": job_id,
        "story": story,
        "question": question,
    }


def _build_grpo_question_like_row(row: Dict[str, Any]) -> Dict[str, Any]:
    ctx = _row_context(row)
    metadata = ctx["metadata"]
    extra = ctx["extra"]
    options = metadata.get("option_list") or row.get("option_list") or parse_option_list(row.get("options"))
    gold_text = metadata.get("gold_text") or row.get("gold_text") or ""
    gold_label = str(row.get("label") or extra.get("gold_label") or "").strip().upper()
    if not gold_label and options and gold_text in options:
        gold_label = OPTION_LETTERS[: len(options)][options.index(gold_text)]

    return {
        "question_type": metadata.get("ability") or row.get("ability") or extra.get("question_type") or row.get("question_type") or "",
        "question": metadata.get("question") or row.get("question") or "",
        "GT": gold_text,
        "gold_text": gold_text,
        "gold_label": gold_label,
        "options": options,
        "metadata": metadata.get("question_metadata") or row.get("question_metadata") or {},
        "source_kind": "grpo",
        "row_seed": ctx["seed"] or 0,
        "job_id": ctx["job_id"],
        "task_type": ctx["task_type"],
        "question_index": extra.get("question_index") or row.get("question_index") or 0,
    }


def _build_accepted_question_like_row(question: Dict[str, Any], row_seed: int, question_index: int) -> Dict[str, Any]:
    return {
        **question,
        "source_kind": "accepted",
        "row_seed": row_seed,
        "question_index": question_index,
    }


def is_open_correct(raw: str, gold: str) -> bool:
    pred = normalize_text(raw)
    target = normalize_text(gold)
    if not pred or not target:
        return False
    if pred == target:
        return True
    return target in pred or pred in target


def evaluate_question(
    client: OpenAICompatibleLLM,
    story: str,
    question: Dict[str, Any],
    *,
    job_id: str,
    row_seed: int,
    question_index: int,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    adapter = SocialToMOutputAdapter()
    options = question.get("options")
    if not isinstance(options, list) or not options:
        options = adapter._build_options(
            question,
            __import__("random").Random(row_seed + question_index),
            min_options=3,
            max_options=6,
        )
    options = [str(option).strip() for option in options if str(option or "").strip()]
    gold = str(question.get("gold_text") or question.get("GT") or "").strip()
    gold_label = str(question.get("gold_label") or "").strip().upper()
    valid_letters = OPTION_LETTERS[: len(options)]
    if not gold_label and gold in options:
        gold_label = valid_letters[options.index(gold)]

    if args.mode == "choice":
        prompt = build_choice_prompt(story, question, options)
    else:
        prompt = build_open_prompt(story, question)

    outputs = client.generate_many(
        prompt,
        n=args.k,
        system_prompt="",
        temperature=args.temperature,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    )
    attempts = []
    correct_count = 0
    first_pred = ""
    for repeat, raw in enumerate(outputs):
        thinking, final_answer = split_thinking_and_final_answer(raw)
        if args.mode == "choice":
            pred = extract_choice(final_answer, valid_letters)
            is_correct = bool(pred and pred == gold_label)
        else:
            pred = str(final_answer or "").strip()
            is_correct = is_open_correct(pred, gold)
        if repeat == 0:
            first_pred = pred
        correct_count += int(is_correct)
        attempts.append(
            {
                "repeat": repeat,
                "raw": raw,
                "thinking": thinking,
                "final_answer": final_answer,
                "pred": pred,
                "is_correct": is_correct,
            }
        )

    if args.mode == "choice":
        pred_pool = [item["pred"] for item in attempts if item.get("pred") in valid_letters]
        if pred_pool:
            counts = Counter(pred_pool)
            best = max(counts.values())
            winners = {pred for pred, count in counts.items() if count == best}
            majority_vote_pred = next(
                (item["pred"] for item in attempts if item.get("pred") in winners),
                "",
            )
            majority_vote_tie = len(winners) > 1
        else:
            majority_vote_pred = ""
            majority_vote_tie = False
        majority_vote_correct = bool(majority_vote_pred and majority_vote_pred == gold_label)
    else:
        normalized_pool = [(normalize_text(item["pred"]), item["pred"]) for item in attempts if normalize_text(item["pred"])]
        if normalized_pool:
            counts = Counter(key for key, _ in normalized_pool)
            best = max(counts.values())
            winners = {key for key, count in counts.items() if count == best}
            majority_vote_pred = next(
                (raw_pred for key, raw_pred in normalized_pool if key in winners),
                "",
            )
            majority_vote_tie = len(winners) > 1
        else:
            majority_vote_pred = ""
            majority_vote_tie = False
        majority_vote_correct = bool(majority_vote_pred and is_open_correct(majority_vote_pred, gold))

    return {
        "job_id": job_id,
        "grpo_id": build_grpo_id(job_id, question, question_index, question.get("task_type")),
        "question_index": question_index,
        "question_type": question.get("question_type"),
        "question": question.get("question"),
        "gold": gold,
        "mode": args.mode,
        "options": options if args.mode == "choice" else None,
        "gold_label": gold_label if args.mode == "choice" else None,
        "source_kind": question.get("source_kind"),
        "correct_count": correct_count,
        "total": len(outputs),
        "pass_at_k": correct_count > 0,
        "acc": correct_count / max(1, len(outputs)),
        "acc_at_1": float(bool(first_pred and ((args.mode == "choice" and first_pred == gold_label) or (args.mode != "choice" and is_open_correct(first_pred, gold))))),
        "majority_vote_pred": majority_vote_pred,
        "majority_vote_tie": majority_vote_tie,
        "majority_vote_correct": majority_vote_correct,
        "majority_vote_acc": float(majority_vote_correct),
        "attempts": attempts,
    }


def evaluate_row(row: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    started = time.time()
    client = OpenAICompatibleLLM.from_named_env(
        api_key_env=args.api_key_env,
        base_url_env=args.base_url_env,
        model_env=args.model_env,
        model_default=args.model,
        allow_empty_api_key=args.allow_empty_api_key,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
    )
    ctx = _row_context(row)
    question_results: List[Dict[str, Any]] = []
    out = dict(row)

    if isinstance(row.get("questions"), list) and row.get("questions"):
        story = ctx["story"]
        questions = row.get("questions") or []
        for idx, question in enumerate(questions):
            q_like = _build_accepted_question_like_row(question, int(ctx["seed"] or 0), idx)
            qres = evaluate_question(
                client,
                story,
                q_like,
                job_id=str(ctx["job_id"]),
                row_seed=int(ctx["seed"] or 0),
                question_index=idx,
                args=args,
            )
            qres["grpo_id"] = build_grpo_id(str(ctx["job_id"]), q_like, idx, ctx["task_type"])
            question_results.append(qres)

        questions_with_qwen = []
        for idx, question in enumerate(questions):
            q_copy = dict(question)
            if idx < len(question_results):
                q_copy["qwen_eval"] = compact_question_eval(question_results[idx])
            questions_with_qwen.append(q_copy)
        out["questions"] = questions_with_qwen
    else:
        q_like = _build_grpo_question_like_row(row)
        qres = evaluate_question(
            client,
            ctx["story"],
            q_like,
            job_id=str(ctx["job_id"]),
            row_seed=int(ctx["seed"] or 0),
            question_index=int(q_like.get("question_index") or 0),
            args=args,
        )
        qres["grpo_id"] = build_grpo_id(str(ctx["job_id"]), q_like, int(q_like.get("question_index") or 0), ctx["task_type"])
        question_results.append(qres)

    total_attempts = sum(item["total"] for item in question_results)
    total_correct = sum(item["correct_count"] for item in question_results)
    passed_questions = sum(1 for item in question_results if item["pass_at_k"])
    total_questions = len(question_results)

    out["qwen_eval"] = {
        "model": os.environ.get(args.model_env) or args.model,
        "job_id": str(ctx["job_id"]),
        "input_kind": "accepted" if isinstance(row.get("questions"), list) and row.get("questions") else "grpo",
        "base_url_env": args.base_url_env,
        "mode": args.mode,
        "k": args.k,
        "acc": total_correct / max(1, total_attempts),
        "pass_at_k": passed_questions / max(1, total_questions),
        "passed_questions": passed_questions,
        "total_questions": total_questions,
        "elapsed_sec": round(time.time() - started, 3),
        "question_results": question_results,
    }
    return out


def build_grpo_id(job_id: str, question: Dict[str, Any], question_index: int, task_type: Optional[str]) -> str:
    task = task_type or "unknown"
    qtype = question.get("question_type", "q")
    return f"socialtom_{job_id}_{task}_{qtype}_{question_index:04d}"


def compact_question_eval(qres: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "grpo_id": qres.get("grpo_id"),
        "mode": qres.get("mode"),
        "k": qres.get("total"),
        "acc": qres.get("acc"),
        "acc_at_1": qres.get("acc_at_1"),
        "pass_at_k": qres.get("pass_at_k"),
        "majority_vote_pred": qres.get("majority_vote_pred"),
        "majority_vote_tie": qres.get("majority_vote_tie"),
        "majority_vote_correct": qres.get("majority_vote_correct"),
        "majority_vote_acc": qres.get("majority_vote_acc"),
        "correct_count": qres.get("correct_count"),
        "total": qres.get("total"),
        "gold_label": qres.get("gold_label"),
        "options": qres.get("options"),
    }


def flatten_question_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    flat = []
    for row in rows:
        ctx = _row_context(row)
        for qres in (row.get("qwen_eval") or {}).get("question_results") or []:
            flat.append(
                {
                    "job": ctx["job"],
                    "job_id": ctx["job_id"],
                    "task_type": ctx["task_type"],
                    "difficulty": ctx["difficulty"],
                    "seed": ctx["seed"],
                    "story_text": ctx["story"],
                    "input_kind": (row.get("qwen_eval") or {}).get("input_kind"),
                    "quality": {
                        "accept": ctx["quality"].get("accept"),
                        "difficulty": ctx["quality"].get("difficulty"),
                        "scores": ctx["quality"].get("scores"),
                    },
                    "grpo_id": qres.get("grpo_id"),
                    "question_index": qres.get("question_index"),
                    "question_type": qres.get("question_type"),
                    "question": qres.get("question"),
                    "gold": qres.get("gold"),
                    "mode": qres.get("mode"),
                    "options": qres.get("options"),
                    "gold_label": qres.get("gold_label"),
                    "qwen_correct_count": qres.get("correct_count"),
                    "qwen_total": qres.get("total"),
                    "qwen_acc": qres.get("acc"),
                    "qwen_acc_at_1": qres.get("acc_at_1"),
                    "qwen_pass_at_k": qres.get("pass_at_k"),
                    "qwen_majority_vote_pred": qres.get("majority_vote_pred"),
                    "qwen_majority_vote_tie": qres.get("majority_vote_tie"),
                    "qwen_majority_vote_correct": qres.get("majority_vote_correct"),
                    "qwen_majority_vote_acc": qres.get("majority_vote_acc"),
                    "qwen_attempts": qres.get("attempts"),
                }
            )
    return flat


def flatten_thinking_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    flat = []
    for row in rows:
        ctx = _row_context(row)
        qwen = row.get("qwen_eval") or {}
        for qres in qwen.get("question_results") or []:
            for attempt in qres.get("attempts") or []:
                flat.append(
                    {
                        "job": ctx["job"],
                        "job_id": ctx["job_id"],
                        "task_type": ctx["task_type"],
                        "difficulty": ctx["difficulty"],
                        "seed": ctx["seed"],
                        "story_text": ctx["story"],
                        "input_kind": qwen.get("input_kind"),
                        "quality": {
                            "accept": ctx["quality"].get("accept"),
                            "difficulty": ctx["quality"].get("difficulty"),
                            "scores": ctx["quality"].get("scores"),
                        },
                        "grpo_id": qres.get("grpo_id"),
                        "question_index": qres.get("question_index"),
                        "question_type": qres.get("question_type"),
                        "question": qres.get("question"),
                        "gold": qres.get("gold"),
                        "mode": qres.get("mode"),
                        "options": qres.get("options"),
                        "gold_label": qres.get("gold_label"),
                        "repeat": attempt.get("repeat"),
                        "raw": attempt.get("raw"),
                        "thinking": attempt.get("thinking"),
                        "final_answer": attempt.get("final_answer"),
                        "pred": attempt.get("pred"),
                        "is_correct": attempt.get("is_correct"),
                    }
                )
    return flat


def build_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    task_counts = defaultdict(Counter)
    difficulty_counts = Counter()
    acc_sum = 0.0
    pass_sum = 0.0
    acc_at_1_sum = 0.0
    majority_vote_sum = 0.0
    evaluated = 0
    question_acc_sum = 0.0
    question_pass_sum = 0.0
    question_acc_at_1_sum = 0.0
    question_majority_vote_sum = 0.0
    question_total = 0
    qtype_stats = defaultdict(lambda: {"correct": 0, "total": 0, "pass": 0, "questions": 0, "acc_at_1": 0.0, "majority_vote_acc": 0.0})

    for row in rows:
        ctx = _row_context(row)
        task = ctx["task_type"]
        qwen = row.get("qwen_eval") or {}
        if ctx["difficulty"] is not None:
            difficulty_counts[str(ctx["difficulty"])] += 1
        if not qwen:
            continue
        evaluated += 1
        acc_sum += float(qwen.get("acc") or 0)
        pass_sum += float(qwen.get("pass_at_k") or 0)
        acc_at_1_sum += float(qwen.get("acc_at_1") or 0)
        majority_vote_sum += float(qwen.get("majority_vote_acc") or 0)
        task_counts[task]["items"] += 1
        task_counts[task]["passed_questions"] += int(qwen.get("passed_questions") or 0)
        task_counts[task]["total_questions"] += int(qwen.get("total_questions") or 0)
        for qres in qwen.get("question_results") or []:
            qtype = qres.get("question_type") or "unknown"
            stat = qtype_stats[qtype]
            stat["correct"] += int(qres.get("correct_count") or 0)
            stat["total"] += int(qres.get("total") or 0)
            stat["pass"] += int(bool(qres.get("pass_at_k")))
            stat["questions"] += 1
            stat["acc_at_1"] += float(qres.get("acc_at_1") or 0)
            stat["majority_vote_acc"] += float(qres.get("majority_vote_acc") or 0)
            question_acc_sum += float(qres.get("acc") or 0)
            question_pass_sum += float(bool(qres.get("pass_at_k")))
            question_acc_at_1_sum += float(qres.get("acc_at_1") or 0)
            question_majority_vote_sum += float(qres.get("majority_vote_acc") or 0)
            question_total += 1

    return {
        "items": len(rows),
        "evaluated_items": evaluated,
        "mean_item_acc": acc_sum / evaluated if evaluated else 0,
        "mean_item_pass_at_k": pass_sum / evaluated if evaluated else 0,
        "mean_item_acc_at_1": acc_at_1_sum / evaluated if evaluated else 0,
        "mean_item_majority_vote_acc": majority_vote_sum / evaluated if evaluated else 0,
        "questions": question_total,
        "mean_question_acc": question_acc_sum / question_total if question_total else 0,
        "mean_question_pass_at_k": question_pass_sum / question_total if question_total else 0,
        "mean_question_acc_at_1": question_acc_at_1_sum / question_total if question_total else 0,
        "mean_question_majority_vote_acc": question_majority_vote_sum / question_total if question_total else 0,
        "difficulty_distribution": dict(sorted(difficulty_counts.items(), key=lambda x: _difficulty_sort_key(x[0]))),
        "by_task": {
            task: {
                **dict(counts),
                "question_pass_rate": counts["passed_questions"] / max(1, counts["total_questions"]),
            }
            for task, counts in sorted(task_counts.items())
        },
        "by_question_type": {
            qtype: {
                **stat,
                "acc": stat["correct"] / max(1, stat["total"]),
                "pass_rate": stat["pass"] / max(1, stat["questions"]),
                "acc_at_1": stat["acc_at_1"] / max(1, stat["questions"]),
                "majority_vote_acc": stat["majority_vote_acc"] / max(1, stat["questions"]),
            }
            for qtype, stat in sorted(qtype_stats.items())
        },
    }


def main() -> None:
    args = parse_args()
    env_path = load_env(args.env_file)
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_name("accepted_with_qwen.jsonl")
    question_output_path = (
        Path(args.question_output)
        if args.question_output
        else input_path.with_name("qwen_question_results.jsonl")
    )
    thinking_output_path = (
        Path(args.thinking_output)
        if args.thinking_output
        else input_path.with_name("qwen_thinking.jsonl")
    )
    summary_path = Path(args.summary) if args.summary else input_path.with_name("qwen_summary.json")

    rows = read_jsonl(input_path)
    print(f"Loaded env file: {env_path or 'environment only'}")
    print(f"Rows: {len(rows)} | workers: {args.workers} | model: {os.environ.get(args.model_env) or args.model}")
    print(f"Input: {input_path.resolve()}")
    print(f"Output: {output_path.resolve()}")
    print(f"Question output: {question_output_path.resolve()}")
    print(f"Thinking output: {thinking_output_path.resolve()}")

    evaluated_rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(evaluate_row, row, args) for row in rows]
        for completed, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            evaluated_rows.append(row)
            qwen = row.get("qwen_eval") or {}
            job = row.get("job") or {}
            print(
                f"[{completed}/{len(rows)}] {job.get('task_type')} "
                f"acc={qwen.get('acc'):.3f} pass@{args.k}={qwen.get('pass_at_k'):.3f}",
                flush=True,
            )

    write_jsonl(output_path, evaluated_rows)
    question_rows = flatten_question_rows(evaluated_rows)
    write_jsonl(question_output_path, question_rows)
    thinking_rows = flatten_thinking_rows(evaluated_rows)
    write_jsonl(thinking_output_path, thinking_rows)
    summary = build_summary(evaluated_rows)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
