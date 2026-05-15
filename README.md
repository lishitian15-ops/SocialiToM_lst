# SocialiToM

**Social Theory-of-Mind (ToM) story generation with deterministic belief tracking.**

SocialiToM is a Python library for generating Theory-of-Mind evaluation stories grounded in social scenarios (emotions, goals, relationships, pragmatics). All ground-truth labels are computed deterministically via rule engines — zero LLM annotation required.

## Features

- **Deterministic GT**: All answers come from rule-based engines (`SocialBeliefTracker`), not LLM judgment
- **30 question types**: emotion attribution, goal inference, faux pas detection, hinting, scalar implicature, strange story, social consequence (9 dimensions), and more
- **7 task types**: `emotion_attribution`, `faux_pas`, `hinting`, `social_consequence`, `scalar_implicature`, `strange_story`, `persuasion`
- **4 extensions**: agent profile (cultural/sentimental/persona), cue-style NL (visual/vocal cues), emotion arc (transition/mixture/unexpected), pragmatic (irony/humor/lies)
- **Chain-of-Thought**: Auto-generated CoT traces from tracker state
- **Output adapters**: Convert to EmoBench, FANToM, SocialIQA, ToMBench formats

## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Quick Start

```python
from social_tom.pipeline.pipeline import generate_story

result = generate_story(
    task_type="emotion_attribution",
    difficulty="easy",
    seed=42,
)

print(result["story_text"])
for q in result["questions"]:
    print(q["question"], "→", q["GT"])
```

Or run the example:

```bash
python examples/quickstart.py
```

## Package Structure

```
social_tom/
├── core/
│   ├── world_state.py          # AgentState, Goal, RelationshipState, SocialWorldState
│   ├── belief_tracker.py       # SocialBeliefTracker — 14 atomic actions
│   ├── emotion_rules.py        # Emotion rule engine (25+ rules)
│   └── question_generator.py   # 30 question types
├── rules/
│   ├── pragmatic_rules.py      # Hinting / Scalar Implicature / Faux Pas / Strange Story / Persuasion
│   └── social_consequence.py   # SocialIQA 9-dimension rule engine
├── extensions/
│   ├── agent_profile.py        # Cultural / sentimental / persona profile
│   ├── cue_style_nl.py         # Visual / vocal cue NL style
│   ├── emotion_arc.py          # Emotion transition / mixture / unexpected outcome
│   └── pragmatic_ext.py        # Irony / Sarcasm / Humor / Lies
└── pipeline/
    ├── pipeline.py             # generate_story() — unified entry point
    ├── story_context.py        # Context pool (people / scenarios / relationships)
    ├── story_infiller.py       # Structured script → natural language
    ├── cot_generator.py        # Auto Chain-of-Thought
    ├── distractor_generator.py # MCQ distractors
    └── output_adapter.py       # Multi-dataset format adapters
```

## API Reference

### `generate_story()`

```python
from social_tom.pipeline.pipeline import generate_story

result = generate_story(
    task_type="emotion_attribution",  # emotion_attribution | faux_pas | hinting | social_consequence | scalar_implicature | strange_story | persuasion
    extensions=None,                  # ["agent_profile", "cue_style_nl", "emotion_arc", "pragmatic_ext"]
    difficulty="medium",              # easy | medium | hard
    context=None,                     # Custom context dict
    llm_client=None,                  # Optional LLM client for NL infilling
    seed=None,
)
```

**Returns:**
```python
{
    "story_text": str,
    "questions": [{"question_type": str, "question": str, "GT": ..., "distractors": [...]}],
    "GT_answers": {"question_type": answer, ...},
    "CoT": {"question_type": cot_text, ...},
    "metadata": {"task_type": str, "people": [...], ...},
}
```

### `SocialBeliefTracker`

```python
from social_tom.core.belief_tracker import SocialBeliefTracker

tracker = SocialBeliefTracker(
    people=["Alice", "Bob"],
    initial_relations={"Alice_Bob": "colleague"},
)

tracker.set_goal("Alice", "get_promotion", importance="high")
tracker.perform_action("Alice", "helped_other", target="Bob")
tracker.block_goal("Bob", "goal_x", by="circumstance")

print(tracker.get_emotion("Alice"))  # → "satisfaction"
```
