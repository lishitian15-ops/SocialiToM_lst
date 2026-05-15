"""
SocialToM 输出适配器。
"""

from typing import Dict, List
import json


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

    def to_jsonl(self, story_output: Dict, target_format: str = "general") -> str:
        if target_format == "emobench":
            data = self.to_emobench(story_output)
        elif target_format == "socialiqa":
            data = self.to_socialiqa(story_output)
        elif target_format == "tombench":
            data = self.to_tombench(story_output)
        else:
            data = story_output

        lines = []
        for item in data.get("items", [data]):
            lines.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(lines)
