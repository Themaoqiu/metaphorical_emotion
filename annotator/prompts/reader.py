"""Single merged reader call, written to the human annotation standards.

Every definition below is taken from the guideline sections of the source
datasets, so reader output is comparable with their human labels:

- Metaphor occurrence: MultiMET 3.4 / MultiMM 3.3 / EmoMeta 3.3 (Sorm & Steen
  2018: find incongruous units, state ONE non-reversible "A is B" identity
  relation), with the inclusion/exclusion boundaries of M3R-Bench Table 8.
- Target / source: EmoMeta 3.3 (Lakoff & Johnson: target = abstract concept
  conveyed, source = concrete concept used to express it); direction checked by
  the paraphrase "Target is represented/understood as Source" (M3R-Bench).
- Emotion: EmoMeta 3.3 category glosses (hub-10 = EmoMeta's 10 classes).
  Image/text conflict rule from EmoMeta 3.2: if only one modality carries emotion
  use it; if they conflict, take the more intense one.
- Sentiment stance rule (M3R-Bench): judge the complete image-text pair; mixed
  valence follows the dominant communicative focus; purely descriptive or sales
  content without a clear affective stance is neutral.

Field order matters: literal fields come first, so the reader commits to a
literal reading before it is asked anything figurative.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from ..taxonomy import HUB_LABELS

READER_SYSTEM_PROMPT = (
    "You are a trained annotator for a multimodal metaphor and emotion dataset. "
    "You apply the annotation guideline below exactly as the human annotators of "
    "MultiMET, MultiMM and EmoMeta did. Ground every judgement in what is visible "
    "in the image and its text. Answer the steps strictly in order and never revise "
    "an earlier answer in light of a later step. Respond with one valid JSON object "
    "and nothing else: no markdown, no code fences, no commentary."
)

# EmoMeta 3.3 glosses, near-verbatim. 'neutral' follows EmoMeta + M3R-Bench.
EMOTION_GUIDE = {
    "joy": "a sense of happiness, optimism and relaxation, embracing feelings of tranquility and ecstasy",
    "love": "a profound positive state of deep, sincere affection towards individuals or entities; warm attraction, intense passion, selfless dedication, typically between family members, friends or romantic partners",
    "trust": "the belief that someone or something is good, sincere and honest; acceptance, liking and appreciation",
    "fear": "a negative sensation in the face of danger or something frightening; worry, anxiety, panic, apprehension, terror",
    "sadness": "the state of confronting loss and pain; frustration, pensiveness or grief",
    "disgust": "a profound aversion towards someone or something deemed unacceptable or distasteful; disinterest, dislike, loathing",
    "anger": "a potent emotion when confronted with something bad or unjust; trouble, rage, annoyance, intense displeasure",
    "surprise": "the emotion elicited by unforeseen or sudden events; distraction and amazement",
    "anticipation": "looking forward to something expected; interest, expectation, eagerness about what will happen",
    "neutral": "no clear affective stance: primarily descriptive, informative, functional or sales-oriented content",
}

METAPHOR_GUIDE = """METAPHOR OCCURRENCE (follow exactly):
A sample is metaphorical when you can find incongruous units in the image and/or text
and state ONE non-reversible identity relation "A is B" between two different
conceptual domains, where A (target) is understood through B (source).
Count as metaphor:
  - graphic fusion: entities from different domains merged into one composite
  - graphic substitution: part of one entity replaced by an entity from another domain
  - shape borrowing: text, logo, product or layout takes the shape of another entity
  - personification: a non-human entity given human features, behaviour or social role
    AS A MAPPING, i.e. the entity stands for some other target (a brand, a group, an
    abstract concept). An animal, pet or cartoon character merely captioned with a
    first-person line ("I surrender", "miss you") is a reaction image, NOT metaphor.
  - symbolic transformation: the target is represented by a concrete symbol projecting a specific property
  - text-grounded mapping: the text uses a visible entity to conceptualise another object or state
  - homophone / wordplay: a word is replaced by a same- or similar-sounding word whose
    referent is shown in the image, so the picture and the pun refer to each other
    (e.g. Chinese 鸭 for 呀, 雨我无瓜 for 与我无关, 方 for 慌). Count these as metaphor:
    the source datasets' human annotators do, and their target/source fields record
    exactly this substituted-word pair
Do NOT count:
  - ordinary co-occurrence or overlap of objects without identity fusion
  - decoration, generic typography, coincidental visual similarity
  - a person simply appearing next to an object or animal
  - reaction images: a person, animal or character whose expression is used to show the
    poster's own feeling, even when it "speaks" through a caption
  - a caption simply describing a situation the image depicts ("when you ...")
  - slogans, exaggeration or emotional wording with no entity-level mapping and no
    sound-based substitution
  - theme-level symbolism with no identifiable target-source pair
  - irony or humour alone (irony is not metaphor unless an A-is-B mapping is also present)"""

DOMAIN_GUIDE = """TARGET AND SOURCE:
  target = the (usually abstract) concept the sample is really about;
  source = the (usually concrete) concept used to express it.
  Check direction with: "<target> is represented / understood as <source>".
  Example: "time is money" -> target "time", source "money".
  For a homophone, follow the datasets' convention: target = the word actually written,
  source = the word it stands in for (e.g. target "鸭", source "呀").
  Keep the single most salient pair that best explains the communicative intent.
  Prefer concrete, grounded entities over vague themes. Use short noun phrases, in the
  sample's dominant language."""

EMOTION_RULES = """EMOTION CONVEYED (the emotion the sample is intended to convey to a viewer):
  - Judge the complete image-text pair, not the image alone.
  - If only the image or only the text carries an emotion, use that one.
  - If image and text conflict, take the MORE INTENSE emotion of the two.
  - Mixed valence: follow the dominant communicative focus.
  - Use 'neutral' only when there is no clear affective stance (descriptive, informative,
    functional or sales-oriented content). Do NOT default to neutral when unsure; put the
    mass on the closest emotion instead.
  - Humour is not itself an emotion: decide what attitude the joke expresses (e.g. mocking
    -> disgust/anger, self-pity -> sadness, cute affection -> love, plain fun -> joy)."""


def _emotion_block() -> str:
    return "\n".join(f"  - {label}: {EMOTION_GUIDE[label]}" for label in HUB_LABELS)


def build_reader_prompt(ocr_text: Optional[str] = None) -> str:
    """Prompt for the merged reader call. Readers never see any gold field."""
    text_line = f'\nText that appears in or with the image: "{ocr_text}"\n' if ocr_text else ""
    return f"""Annotate this sample following the guideline.
{text_line}
EMOTION LABELS (use exactly these names):
{_emotion_block()}

{METAPHOR_GUIDE}

{DOMAIN_GUIDE}

{EMOTION_RULES}

Answer IN ORDER:

STEP 1 - Literal reading (before any figurative interpretation).
  a) "literal_caption": only what is physically visible: objects, people, actions, setting,
     and the text shown. No interpretation, no evaluative adjectives
     (not "exhausted", "ironic", "heartwarming").
  b) "literal_emotion": taking the scene completely at face value with NO figurative
     reading, which single emotion label does it depict?
  c) "literal_scene_stands_alone": true if the scene read literally is still a coherent,
     meaningful situation on its own; false if it only makes sense figuratively.

STEP 2 - Metaphor (apply METAPHOR OCCURRENCE strictly).
  d) "is_metaphor": true or false.
  e) "metaphor_mechanism": one of graphic_fusion, graphic_substitution, shape_borrowing,
     personification, symbolic_transformation, text_grounded_mapping, homophone, or "" if false.
  f) "target_domain": "" if not metaphorical.
  g) "source_domain": "" if not metaphorical.
  h) "mapping_explanation": one sentence "<target> is understood as <source> because ...",
     or "" if not metaphorical.

STEP 3 - Emotion conveyed (apply EMOTION CONVEYED).
  i) "emotion_distribution": probability distribution over the emotion labels above;
     non-negative, sums to 1. Spread the mass only when genuinely ambiguous.
  j) "confidence": 0 to 1.

Output exactly these keys:
{{"literal_caption": "...", "literal_emotion": "...", "literal_scene_stands_alone": true,
 "is_metaphor": true, "metaphor_mechanism": "...", "target_domain": "...",
 "source_domain": "...", "mapping_explanation": "...",
 "emotion_distribution": {{"joy": 0.0, "...": 0.0}}, "confidence": 0.0}}"""


REQUIRED_KEYS = (
    "literal_caption",
    "literal_emotion",
    "literal_scene_stands_alone",
    "is_metaphor",
    "emotion_distribution",
)


def parse_reader_response(raw: str) -> Dict[str, Any]:
    """Parse and validate a reader reply. Raises ValueError on malformed output."""
    try:
        parsed: Any = json.loads(raw)
    except Exception:
        parsed = json.loads(_strip_fences(raw))
    if not isinstance(parsed, dict):
        raise ValueError(f"reader returned non-object JSON: {str(parsed)[:200]}")

    missing = [key for key in REQUIRED_KEYS if key not in parsed]
    if missing:
        raise ValueError(f"reader response missing keys {missing}")

    dist = parsed["emotion_distribution"]
    if not isinstance(dist, dict) or not dist:
        raise ValueError("emotion_distribution must be a non-empty object")
    clean: Dict[str, float] = {}
    for key, value in dist.items():
        label = str(key).strip().lower()
        if label in HUB_LABELS:
            clean[label] = max(0.0, float(value))
    total = sum(clean.values())
    if total <= 0:
        raise ValueError(f"emotion_distribution has no usable hub mass: {list(dist)[:8]}")
    parsed["emotion_distribution"] = {k: v / total for k, v in clean.items()}
    parsed["is_metaphor"] = _as_bool(parsed["is_metaphor"])
    parsed["literal_scene_stands_alone"] = _as_bool(parsed["literal_scene_stands_alone"])
    return parsed


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("true", "yes", "1")


def _strip_fences(raw: str) -> str:
    """Pull the JSON object out of a reply that may be wrapped in fences or
    preceded by reasoning prose (reasoning models emit the latter)."""
    text = raw.strip()
    if "```" in text:
        blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        for block in reversed(blocks):          # last fenced block wins
            if "{" in block:
                text = block
                break
    # Last balanced {...} in the text: reasoning prose comes first, answer last.
    best = ""
    depth = start = 0
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0 and i - start > len(best):
                best = text[start : i + 1]
    return best or text
