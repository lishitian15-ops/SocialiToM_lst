"""
SocialiToM LLM-backed story infilling example.

Expected environment variables:
  OPENAI_API_KEY
  OPENAI_BASE_URL
  OPENAI_MODEL
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from social_tom.pipeline.llm_client import OpenAICompatibleLLM, load_env
from social_tom.pipeline.pipeline import generate_story


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-type", default="emotion_attribution")
    parser.add_argument("--difficulty", default="medium", choices=["easy", "medium", "hard"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-file", default=None)
    args = parser.parse_args()

    env_path = load_env(args.env_file)
    client = OpenAICompatibleLLM.from_env()

    result = generate_story(
        task_type=args.task_type,
        difficulty=args.difficulty,
        seed=args.seed,
        llm_client=client,
    )

    print(f"Loaded env file: {env_path or 'environment only'}")
    print(f"Model: {client.model}")
    print()
    print("=== LLM Story ===")
    print(result["story_text"])
    print()
    print("=== Questions & Ground Truth ===")
    for q in result["questions"]:
        print(f"[{q.get('question_type')}] {q.get('question')}")
        print(f"GT: {q.get('GT')}")
        if q.get("distractors"):
            print(f"Distractors: {q.get('distractors')}")
        print()


if __name__ == "__main__":
    main()
