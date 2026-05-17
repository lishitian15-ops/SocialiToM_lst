"""
SocialToM 输出适配器。
"""

from typing import Dict, List, Optional
import json
import random


class SocialToMOutputAdapter:

    def to_emobench(self, story_output: Dict) -> Dict:
        questions = story_output.get("questions", [])
        results = []
        for q in questions:
            if "emotion" in q.get("question_type", ""):
                options = [q.get("GT")] + q.get("distractors", [])
                import random
                random.shuffle(options)
                results.append({
                    "story": story_output.get("story_text", ""),
                    "question": q.get("question", ""),
                    "options": options,
                    "answer": q.get("GT", ""),
                    "category": q.get("question_type", ""),
                })
        return {"items": results, "dataset": "EmoBench"}

    def to_socialiqa(self, story_output: Dict) -> Dict:
        questions = story_output.get("questions", [])
        results = []
        for q in questions:
            if "social_consequence" in q.get("question_type", ""):
                dim = q.get("metadata", {}).get("dimension", "")
                results.append({
                    "context": story_output.get("story_text", ""),
                    "question": q.get("question", ""),
                    "answerA": q.get("GT", ""),
                    "answerB": q.get("distractors", [""])[0] if q.get("distractors") else "",
                    "answerC": q.get("distractors", ["", ""])[1] if len(q.get("distractors", [])) > 1 else "",
                    "correct_label": "A",
                    "dimension": dim,
                })
        return {"items": results, "dataset": "SocialIQA"}

    def to_tombench(self, story_output: Dict) -> Dict:
        questions = story_output.get("questions", [])
        results = []
        for q in questions:
            results.append({
                "story": story_output.get("story_text", ""),
                "question": q.get("question", ""),
                "answer": q.get("GT", ""),
                "ability": q.get("question_type", ""),
                "cot": story_output.get("CoT", {}).get(q.get("question_type", ""), ""),
            })
        return {"items": results, "dataset": "ToMBench"}

    def to_grpo_records(
        self,
        story_output: Dict,
        *,
        source_dataset: Optional[str] = None,
        seed: Optional[int] = None,
        min_options: int = 3,
        max_options: int = 6,
        require_quality_accept: bool = True,
    ) -> List[Dict]:
        """Convert generated QA into the current slime GRPO JSONL schema.

        Each returned row has string prompt + string label, matching the
        Hard_ToMDatasets_20260512_converted/master/train.jsonl format.
        """
        quality = story_output.get("quality")
        if require_quality_accept and isinstance(quality, dict) and not quality.get("accept", False):
            return []

        rng = random.Random(seed)
        story = story_output.get("story_text", "")
        metadata = story_output.get("metadata", {})
        task_type = metadata.get("task_type", "")
        dataset = source_dataset or self._dataset_for_task(task_type)
        records = []

        for idx, q in enumerate(story_output.get("questions", [])):
            gt = str(q.get("GT") or "").strip()
            if not gt:
                continue

            options = self._build_options(q, rng, min_options=min_options, max_options=max_options)
            if len(options) < 2:
                continue

            letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(options)]
            label_idx = options.index(gt)
            label = letters[label_idx]
            options_block = "\n".join(f"{letter}. {option}" for letter, option in zip(letters, options))
            prompt = self._build_grpo_prompt(
                story=story,
                question=str(q.get("question", "")).strip(),
                options_block=options_block,
                letters=letters,
            )

            record_id = f"socialtom_{task_type}_{q.get('question_type', 'q')}_{idx:04d}"
            records.append({
                "prompt": prompt,
                "label": label,
                "metadata": {
                    "data_source": "SocialiToM",
                    "ability": q.get("question_type", task_type),
                    "question": q.get("question", ""),
                    "story": story,
                    "source_dataset": dataset,
                    "source_split": "synthetic_socialitom",
                    "extra_info": {
                        "id": record_id,
                        "question_index": idx,
                        "task_type": task_type,
                        "extensions": metadata.get("extensions", []),
                        "difficulty": metadata.get("difficulty", ""),
                        "qc_accept": quality.get("accept") if isinstance(quality, dict) else None,
                        "qc_difficulty": quality.get("difficulty") if isinstance(quality, dict) else None,
                        "qc_scores": quality.get("scores", {}) if isinstance(quality, dict) else {},
                        "qc_critical_issues": quality.get("critical_issues", []) if isinstance(quality, dict) else [],
                        "qc_minor_issues": quality.get("minor_issues", []) if isinstance(quality, dict) else [],
                        "question_metadata": q.get("metadata", {}),
                    },
                    "reward_model": {"ground_truth": label, "style": "rule"},
                    "options": options_block,
                    "option_list": options,
                    "gold_text": gt,
                },
            })

        return records

    def to_grpo_jsonl(self, story_output: Dict, **kwargs) -> str:
        return "\n".join(
            json.dumps(record, ensure_ascii=False)
            for record in self.to_grpo_records(story_output, **kwargs)
        )

    def to_jsonl(self, story_output: Dict, target_format: str = "general") -> str:
        if target_format == "emobench":
            data = self.to_emobench(story_output)
        elif target_format == "socialiqa":
            data = self.to_socialiqa(story_output)
        elif target_format == "tombench":
            data = self.to_tombench(story_output)
        elif target_format == "grpo":
            return self.to_grpo_jsonl(story_output)
        else:
            data = story_output

        lines = []
        for item in data.get("items", [data]):
            lines.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(lines)

    def _dataset_for_task(self, task_type: str) -> str:
        if task_type == "social_consequence":
            return "SocialIQA"
        if task_type in {"emotion_attribution"}:
            return "EmoBench"
        return "ToMBench"

    def _build_options(
        self,
        question: Dict,
        rng: random.Random,
        *,
        min_options: int,
        max_options: int,
    ) -> List[str]:
        gt = str(question.get("GT") or "").strip()
        options = [gt]
        for distractor in question.get("distractors") or []:
            text = str(distractor or "").strip()
            if text and text not in options:
                options.append(text)

        qtype = str(question.get("question_type", ""))
        fallback_pool = self._fallback_distractors(qtype, gt)
        for text in fallback_pool:
            if len(options) >= max_options:
                break
            if text and text not in options:
                options.append(text)

        if len(options) < min_options:
            for text in ["None of the above", "Cannot be determined from the story", "The opposite is true"]:
                if text != gt and text not in options:
                    options.append(text)
                if len(options) >= min_options:
                    break

        options = options[:max_options]
        rng.shuffle(options)
        return options

    def _fallback_distractors(self, question_type: str, gt: str) -> List[str]:
        if "emotion" in question_type or question_type in {"cultural_reason", "arc_final_emotion"}:
            return [
                "neutral", "happiness", "sadness", "anger", "fear",
                "anxiety", "disappointment", "relief", "guilt",
                "embarrassment", "frustration", "gratitude",
            ]
        if question_type.startswith("social_consequence_"):
            return [
                "ignore the situation",
                "feel angry and leave",
                "apologize immediately",
                "gain trust and goodwill",
                "lose credibility",
                "seek more information first",
            ]
        if question_type in {"faux_pas_detect", "scalar_negate"}:
            return ["Yes", "No"]
        if question_type in {"identify_need", "detect_hint"}:
            return [
                "is only making casual conversation",
                "wants the listener to ignore the issue",
                "wants to change the subject",
            ]
        if question_type.startswith("persuasion"):
            return [
                "make the target feel comfortable",
                "avoid discussing the issue",
                "give neutral information",
                "ask for unrelated help",
            ]
        if question_type.startswith("strange"):
            return [
                "self_protection",
                "altruism",
                "face_saving",
                "strategic_deception",
            ]
        if question_type == "irony_detection":
            return [
                "They meant the literal statement sincerely.",
                "They wanted to change the subject.",
                "They were asking for help.",
            ]
        return [
            "None of the above",
            "Cannot be determined from the story",
            "The literal interpretation only",
        ]

    def _build_grpo_prompt(self, story: str, question: str, options_block: str, letters: str) -> str:
        return (
            "<|im_start|>user\n"
            "You are answering a question about a story.\n\n"
            "Story:\n"
            f"{story}\n\n"
            "Question:\n"
            f"{question}\n\n"
            "Options:\n"
            f"{options_block}\n\n"
            "Return only the answer.\n\n"
            f"Output the answer JSON with exactly one uppercase letter ({', '.join(letters)}). "
            f"For example, output {{\"answer\":\"exactly one uppercase letter ({', '.join(letters)})\"}}.\n"
            "First provide your reasoning inside <think>...</think>, then give the final answer.\n"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>"
        )
