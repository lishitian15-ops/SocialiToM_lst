"""
SocialiToM Quickstart Example
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from social_tom.pipeline.pipeline import generate_story

# Generate a simple emotion-attribution story (no LLM required)
result = generate_story(
    task_type="emotion_attribution",
    seed=42,
)

print("=== Story ===")
print(result["story_text"])
print()

print("=== Questions & Ground Truth ===")
for q in result["questions"]:
    print(f"  [{q.get('question_type')}] {q.get('question')}")
    print(f"    GT: {q.get('GT')}")
    print()

print("=== Metadata ===")
meta = result["metadata"]
print(f"  People  : {meta.get('people')}")
print(f"  Task type: {meta.get('task_type')}")
