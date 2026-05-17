"""
Generate one SocialiToM item and run the GPT-backed quality judge.

Expected environment variables:
  OPENAI_API_KEY
  OPENAI_BASE_URL
  OPENAI_MODEL
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from social_tom.pipeline.llm_client import OpenAICompatibleLLM, load_env
from social_tom.pipeline.output_adapter import SocialToMOutputAdapter
from social_tom.pipeline.pipeline import generate_story


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-type", default="emotion_attribution")
    parser.add_argument("--difficulty", default="medium", choices=["easy", "medium", "hard"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--no-llm-judge", action="store_true")
    args = parser.parse_args()

    env_path = load_env(args.env_file)
    client = OpenAICompatibleLLM.from_env(temperature=0.3, max_tokens=1200)

    result = generate_story(
        task_type=args.task_type,
        difficulty=args.difficulty,
        seed=args.seed,
        llm_client=client,
        judge=True,
        judge_with_llm=not args.no_llm_judge,
    )

    adapter = SocialToMOutputAdapter()
    grpo_records = adapter.to_grpo_records(result, seed=args.seed)

    print(f"Loaded env file: {env_path or 'environment only'}")
    print(f"Model: {client.model}")
    print()
    print("=== Story ===")
    print(result["story_text"])
    print()
    print("=== Quality ===")
    print(json.dumps(result["quality"], ensure_ascii=False, indent=2))
    print()
    print("=== GRPO records after QC ===")
    print(len(grpo_records))


if __name__ == "__main__":
    main()
