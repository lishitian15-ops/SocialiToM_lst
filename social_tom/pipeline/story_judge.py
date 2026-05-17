"""
Quality judge for generated SocialiToM examples.

The judge has two layers:
1. deterministic rule checks for malformed examples;
2. optional LLM semantic review with a strict JSON rubric.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from ..core.belief_tracker import SocialBeliefTracker


TASK_QUESTION_PREFIXES = {
    "emotion_attribution": ("emotion_",),
    "faux_pas": ("faux_pas_",),
    "hinting": ("identify_need", "why_indirect", "detect_hint"),
    "social_consequence": ("social_consequence_",),
    "scalar_implicature": ("scalar_",),
    "strange_story": ("strange_",),
    "persuasion": ("persuasion_",),
}

EXTENSION_QUESTION_TYPES = {
    "cultural_shift",
    "cultural_reason",
    "sentimental_inference",
    "trait_driven_emotion",
    "trait_vs_normal",
    "cue_reading",
    "masked_vs_real",
    "arc_final_emotion",
    "mixture_identify",
    "unexpected_explain",
    "irony_detection",
    "sarcasm_emotion",
    "humor_mechanism",
    "lie_type",
    "involuntary_source",
}

GENERIC_BAD_PHRASES = {
    "no social events recorded",
    "lorem ipsum",
    "placeholder",
    "n/a",
    "unknown",
}


class SocialStoryJudge:
    """Run hard validation and optional LLM semantic review."""

    def __init__(
        self,
        llm_client=None,
        *,
        use_llm: bool = True,
        min_story_chars: int = 120,
        min_questions: int = 1,
        accept_threshold: float = 7.0,
    ) -> None:
        self.llm_client = llm_client
        self.use_llm = bool(use_llm and llm_client)
        self.min_story_chars = min_story_chars
        self.min_questions = min_questions
        self.accept_threshold = accept_threshold

    def judge(
        self,
        story_output: Dict[str, Any],
        *,
        tracker: Optional[SocialBeliefTracker] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        hard = self.rule_check(story_output, tracker=tracker, context=context)
        result = {
            "accept": hard["pass"],
            "difficulty": hard["difficulty"],
            "scores": dict(hard["scores"]),
            "critical_issues": list(hard["critical_issues"]),
            "minor_issues": list(hard["minor_issues"]),
            "rule_check": hard,
            "llm_check": None,
        }

        if not hard["pass"]:
            return result

        if self.use_llm:
            llm_result = self.llm_check(story_output, hard=hard, context=context)
            result["llm_check"] = llm_result
            result["accept"] = bool(llm_result.get("accept", False))
            result["difficulty"] = int(llm_result.get("difficulty", hard["difficulty"]))
            result["scores"].update(llm_result.get("scores", {}))
            result["critical_issues"].extend(llm_result.get("critical_issues", []))
            result["minor_issues"].extend(llm_result.get("minor_issues", []))

        return result

    def rule_check(
        self,
        story_output: Dict[str, Any],
        *,
        tracker: Optional[SocialBeliefTracker] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        story = str(story_output.get("story_text") or "").strip()
        questions = story_output.get("questions") or []
        metadata = story_output.get("metadata") or {}
        task_type = str(metadata.get("task_type") or (context or {}).get("task_type") or "").strip()
        people = list(metadata.get("people") or (context or {}).get("people") or [])

        critical: List[str] = []
        minor: List[str] = []
        scores = {
            "story_completeness": 10,
            "qa_alignment": 10,
            "option_quality": 10,
            "logical_consistency": 10,
            "format_validity": 10,
        }

        lowered = story.lower()
        if len(story) < self.min_story_chars:
            critical.append(f"story_too_short:{len(story)}")
            scores["story_completeness"] -= 5
        if any(phrase in lowered for phrase in GENERIC_BAD_PHRASES):
            critical.append("story_contains_placeholder_or_generic_failure")
            scores["story_completeness"] -= 5
        if not questions or len(questions) < self.min_questions:
            critical.append("no_valid_questions")
            scores["qa_alignment"] -= 6

        missing_people = [person for person in people if person and person not in story]
        if missing_people:
            critical.append(f"missing_people:{','.join(missing_people)}")
            scores["story_completeness"] -= min(5, len(missing_people) * 2)

        if tracker is not None:
            script_items = [self._normalize_text(item) for item in tracker.story_script]
            missing_script_items = []
            story_norm = self._normalize_text(story)
            for item in script_items:
                tokens = [t for t in item.split() if len(t) >= 4]
                if tokens and not any(token in story_norm for token in tokens[:4]):
                    missing_script_items.append(item[:80])
            if len(missing_script_items) > max(2, len(script_items) // 2):
                critical.append("story_drops_too_many_structured_events")
                scores["logical_consistency"] -= 5
            elif missing_script_items:
                minor.append(f"some_structured_events_not_surface_obvious:{len(missing_script_items)}")
                scores["logical_consistency"] -= 1

        seen_questions = set()
        for idx, question in enumerate(questions):
            q_issues = self._check_question(question, task_type=task_type)
            for issue in q_issues["critical"]:
                critical.append(f"q{idx}:{issue}")
            for issue in q_issues["minor"]:
                minor.append(f"q{idx}:{issue}")
            scores["qa_alignment"] -= q_issues["qa_penalty"]
            scores["option_quality"] -= q_issues["option_penalty"]
            scores["format_validity"] -= q_issues["format_penalty"]

            q_key = (
                str(question.get("question_type", "")),
                str(question.get("question", "")),
                str(question.get("GT", "")),
            )
            if q_key in seen_questions:
                minor.append(f"q{idx}:duplicate_question")
                scores["qa_alignment"] -= 1
            seen_questions.add(q_key)

        for key in scores:
            scores[key] = max(0, min(10, int(scores[key])))

        difficulty = self._estimate_rule_difficulty(story, questions, metadata, context or {}, tracker)
        passed = not critical and min(scores.values()) >= 5
        return {
            "pass": passed,
            "difficulty": difficulty,
            "scores": scores,
            "critical_issues": critical,
            "minor_issues": minor,
        }

    def llm_check(
        self,
        story_output: Dict[str, Any],
        *,
        hard: Optional[Dict[str, Any]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not self.llm_client:
            return {
                "accept": True,
                "difficulty": (hard or {}).get("difficulty", 5),
                "scores": {},
                "critical_issues": [],
                "minor_issues": ["llm_client_missing"],
            }

        prompt = self._build_llm_prompt(story_output, hard=hard, context=context)
        system_prompt = (
            "You are a strict quality auditor for synthetic Theory-of-Mind training data. "
            "Judge whether the story, question, options, and gold answer form a coherent, "
            "answerable example. Return JSON only."
        )
        raw = self.llm_client.generate(prompt, system_prompt=system_prompt, temperature=0.0)
        parsed = self._extract_json_object(raw)
        return self._normalize_llm_result(parsed, fallback_difficulty=(hard or {}).get("difficulty", 5))

    def _check_question(self, question: Dict[str, Any], *, task_type: str) -> Dict[str, Any]:
        critical: List[str] = []
        minor: List[str] = []
        qa_penalty = 0
        option_penalty = 0
        format_penalty = 0

        qtype = str(question.get("question_type") or "").strip()
        qtext = str(question.get("question") or "").strip()
        gt = str(question.get("GT") or "").strip()
        distractors = [str(d or "").strip() for d in question.get("distractors") or []]
        distractors = [d for d in distractors if d]
        candidate_options = self._candidate_options(question)

        if not qtype:
            critical.append("missing_question_type")
            format_penalty += 4
        if not qtext:
            critical.append("missing_question_text")
            format_penalty += 5
        if not gt:
            critical.append("missing_gold_answer")
            qa_penalty += 5

        if qtype and task_type and not self._qtype_matches_task(qtype, task_type):
            minor.append(f"question_type_not_primary_for_task:{qtype}")
            qa_penalty += 1

        normalized_options = {self._normalize_text(d) for d in distractors}
        if distractors and len(normalized_options) != len(distractors):
            minor.append("duplicate_distractors")
            option_penalty += 2

        if gt and self._normalize_text(gt) in normalized_options:
            critical.append("gold_answer_repeated_in_distractors")
            option_penalty += 5

        if candidate_options:
            normalized_candidates = [self._normalize_text(option) for option in candidate_options]
            if len(set(normalized_candidates)) != len(normalized_candidates):
                minor.append("duplicate_candidate_options")
                option_penalty += 2
            if gt and self._normalize_text(gt) not in set(normalized_candidates):
                critical.append("gold_answer_missing_from_candidate_options")
                option_penalty += 5
            if len(candidate_options) < 2:
                critical.append("not_enough_candidate_options")
                option_penalty += 5

        if qtype in {"faux_pas_detect", "scalar_negate"}:
            valid = {"yes", "no"}
            if self._normalize_text(gt) not in valid:
                critical.append("binary_question_gold_not_yes_no")
                qa_penalty += 4

        if "emotion" in qtype and len(gt) > 80 and not qtype.endswith("cause"):
            minor.append("emotion_answer_too_verbose")
            qa_penalty += 1

        if len(qtext) < 8:
            critical.append("question_text_too_short")
            format_penalty += 3

        return {
            "critical": critical,
            "minor": minor,
            "qa_penalty": qa_penalty,
            "option_penalty": option_penalty,
            "format_penalty": format_penalty,
        }

    def _qtype_matches_task(self, qtype: str, task_type: str) -> bool:
        if qtype in EXTENSION_QUESTION_TYPES:
            return True
        prefixes = TASK_QUESTION_PREFIXES.get(task_type)
        if not prefixes:
            return True
        return qtype.startswith(prefixes)

    def _estimate_rule_difficulty(
        self,
        story: str,
        questions: List[Dict[str, Any]],
        metadata: Dict[str, Any],
        context: Dict[str, Any],
        tracker: Optional[SocialBeliefTracker],
    ) -> int:
        score = 3
        difficulty = str(metadata.get("difficulty") or "").lower()
        score += {"easy": 0, "medium": 2, "hard": 3}.get(difficulty, 1)

        people = metadata.get("people") or context.get("people") or []
        score += max(0, len(people) - 2)

        task_type = metadata.get("task_type") or context.get("task_type")
        if task_type in {"faux_pas", "strange_story", "persuasion", "scalar_implicature"}:
            score += 1
        if task_type in {"hinting", "social_consequence"}:
            score += 2

        variant = str(context.get("story_variant") or "")
        if any(token in variant for token in ["mixed", "threatened", "mistaken", "taboo", "guilt"]):
            score += 1

        if tracker is not None:
            score += min(2, len(tracker.history) // 5)
            if any(
                snap.action_type in {"communicate_indirectly", "make_claim", "perform_unconventional_action"}
                for snap in tracker.history
            ):
                score += 1

        story_sentences = max(1, len(re.findall(r"[.!?]", story)))
        if story_sentences >= 8:
            score += 1
        if len(questions) >= 4:
            score += 1

        return max(1, min(10, score))

    def _build_llm_prompt(
        self,
        story_output: Dict[str, Any],
        *,
        hard: Optional[Dict[str, Any]],
        context: Optional[Dict[str, Any]],
    ) -> str:
        metadata = dict(story_output.get("metadata") or {})
        payload = {
            "task_type": metadata.get("task_type") or (context or {}).get("task_type"),
            "difficulty_label": metadata.get("difficulty"),
            "context": self._compact_context(context or {}),
            "story": story_output.get("story_text", ""),
            "questions": [
                {
                    "question_type": q.get("question_type"),
                    "question": q.get("question"),
                    "gold_answer": q.get("GT"),
                    "distractors": q.get("distractors", []),
                    "candidate_options_for_grpo": self._candidate_options(q),
                    "metadata": q.get("metadata", {}),
                }
                for q in story_output.get("questions", [])
            ],
            "rule_check": hard,
        }
        return (
            "Audit this synthetic Social Theory-of-Mind training example for GRPO.\n\n"
            "Judge these dimensions strictly:\n"
            "1. story_completeness: the story contains enough concrete social context, characters, goals, and events.\n"
            "2. qa_alignment: each question is answerable from the story and the provided gold answer is supported.\n"
            "3. option_quality: distractors/options are plausible, non-duplicate, and do not repeat the gold answer.\n"
            "4. logical_consistency: no contradictions between story, task type, question, and gold answer.\n"
            "5. training_value: the item is useful for ToM/GRPO training, not trivial template noise.\n\n"
            "Reject the item if any gold answer is unsupported, ambiguous, contradicted, or if multiple options are equally correct. "
            "Do not reject merely because the story is unusual or culturally specific.\n\n"
            "Return JSON only with this exact shape:\n"
            "{\n"
            '  "accept": true,\n'
            '  "difficulty": 1,\n'
            '  "scores": {\n'
            '    "story_completeness": 1,\n'
            '    "qa_alignment": 1,\n'
            '    "option_quality": 1,\n'
            '    "logical_consistency": 1,\n'
            '    "training_value": 1\n'
            "  },\n"
            '  "critical_issues": [],\n'
            '  "minor_issues": [],\n'
            '  "reason": "one short concrete reason"\n'
            "}\n\n"
            "All scores and difficulty must be integers from 1 to 10. "
            "Set accept=false if any critical_issues exist or any score is below 6.\n\n"
            "Example:\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
        )

    def _normalize_llm_result(self, obj: Dict[str, Any], *, fallback_difficulty: int) -> Dict[str, Any]:
        scores = obj.get("scores") if isinstance(obj.get("scores"), dict) else {}
        normalized_scores = {
            key: self._to_int_score(scores.get(key), default=7)
            for key in [
                "story_completeness",
                "qa_alignment",
                "option_quality",
                "logical_consistency",
                "training_value",
            ]
        }
        critical = self._string_list(obj.get("critical_issues"))
        minor = self._string_list(obj.get("minor_issues"))
        difficulty = self._to_int_score(obj.get("difficulty"), default=fallback_difficulty)
        accept = bool(obj.get("accept", False)) and not critical and min(normalized_scores.values()) >= 6
        return {
            "accept": accept,
            "difficulty": difficulty,
            "scores": normalized_scores,
            "critical_issues": critical,
            "minor_issues": minor,
            "reason": str(obj.get("reason", "")).strip(),
        }

    def _extract_json_object(self, text: str) -> Dict[str, Any]:
        cleaned = (text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.I)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"No JSON object found in judge response: {cleaned[:300]}")
        parsed = json.loads(cleaned[start : end + 1])
        if not isinstance(parsed, dict):
            raise ValueError("Judge response must be a JSON object.")
        return parsed

    def _compact_context(self, context: Dict[str, Any]) -> Dict[str, Any]:
        keys = [
            "people",
            "scenario",
            "scene_theme",
            "goals",
            "relationships",
            "main_event",
            "story_variant",
            "topic_pool",
            "cultural_background",
            "polarity",
            "stakes",
            "tension",
        ]
        compact = {}
        for key in keys:
            value = context.get(key)
            if key == "relationships" and isinstance(value, dict):
                compact[key] = {f"{a}-{b}": rel for (a, b), rel in value.items()}
            else:
                compact[key] = value
        return compact

    def _normalize_text(self, value: Any) -> str:
        return re.sub(r"\s+", " ", str(value or "").strip().lower())

    def _candidate_options(self, question: Dict[str, Any]) -> List[str]:
        gt = str(question.get("GT") or "").strip()
        options = [gt] if gt else []
        for distractor in question.get("distractors") or []:
            text = str(distractor or "").strip()
            if text and text not in options:
                options.append(text)

        qtype = str(question.get("question_type") or "")
        for text in self._fallback_distractors(qtype, gt):
            if len(options) >= 6:
                break
            if text and text not in options:
                options.append(text)

        if len(options) < 3:
            for text in ["None of the above", "Cannot be determined from the story", "The opposite is true"]:
                if text and text != gt and text not in options:
                    options.append(text)
                if len(options) >= 3:
                    break
        return options[:6]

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

    def _to_int_score(self, value: Any, *, default: int) -> int:
        try:
            score = int(round(float(value)))
        except (TypeError, ValueError):
            score = default
        return max(1, min(10, score))

    def _string_list(self, value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        text = str(value).strip()
        return [text] if text else []


def judge_story_output(
    story_output: Dict[str, Any],
    *,
    tracker: Optional[SocialBeliefTracker] = None,
    context: Optional[Dict[str, Any]] = None,
    llm_client=None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    return SocialStoryJudge(llm_client=llm_client, use_llm=use_llm).judge(
        story_output,
        tracker=tracker,
        context=context,
    )
