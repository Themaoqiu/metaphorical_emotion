"""Single merged reader call, in the style of MetaThinker v1's annotators.

v1 ran three separate passes (caption_generator, meta_generator, cot_generator).
v2 merges them into one call per reader, but keeps v1's wording: the pathway
definitions and the emotion glosses are the same sentences (annotator/prompts/
style.py), and the tags keep their v1 meaning.

Where v1 took a field on faith, v2 adds the guideline the source datasets'
human annotators actually used:
- metaphor occurrence: MultiMET 3.4 / MultiMM 3.3 / EmoMeta 3.3 (Sorm & Steen
  2018: find incongruous units, state ONE non-reversible "A is B" relation),
  with M3R-Bench Table 8's inclusion/exclusion boundaries.
- target / source: EmoMeta 3.3 (Lakoff & Johnson), direction checked by the
  paraphrase "Target is represented/understood as Source".
- image/text conflict: EmoMeta 3.2 - use whichever modality carries the
  emotion; if they conflict, take the more intense one.

Field order matters: the literal fields come first, so the reader commits to a
literal reading before it is asked anything figurative.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from ..taxonomy import HUB_LABELS
from .style import PATHWAY_DEFINITIONS, emotion_block

READER_SYSTEM_PROMPT = (
    "You are an expert metaphorical image emotion analysis assistant, annotating a "
    "multimodal metaphor and emotion dataset.\n\n"
    "You will see one image, and sometimes the text that appears in or with it.\n\n"
    "Your task:\n"
    "- Observe the key elements that convey the meaning of the image.\n"
    "- Judge whether there is a metaphor in the image content, following the guideline given "
    "to you, and if there is, name its comprehension pathway and its domains.\n"
    "- Decide which emotion the image conveys.\n"
    "- Answer the steps strictly in the order given, and never revise an earlier answer in "
    "light of a later one.\n"
    "- Ground every judgement in what is actually visible in the image.\n"
    "- Use English only.\n\n"
    "Output JSON only, and do not output any other tags, markdown, code fences or commentary."
)

METAPHOR_GUIDE = """Judge whether there is a metaphor in the image content.
There is a metaphor when you can find incongruous units in the image and/or its text and state
one non-reversible "A is B" identity relation between two different conceptual domains, where A
(the target) is understood through B (the source).

Count as a metaphor:
- graphic fusion: entities from different domains are merged into one composite.
- graphic substitution: part of one entity is replaced by an entity from another domain.
- shape borrowing: text, a logo, a product or a layout takes the shape of another entity.
- personification: a non-human entity is given human features, behaviour or a social role as a
  mapping, that is, the entity stands for some other target such as a brand, a group or an
  abstract concept. An animal, pet or cartoon character merely captioned with a first-person
  line ("I surrender", "miss you") is a reaction image, not a metaphor.
- symbolic transformation: the target is represented by a concrete symbol that projects a
  specific property onto it.
- text-grounded mapping: the text uses a visible entity to conceptualise another object or state.
- homophone or wordplay: a word is replaced by a same-sounding or similar-sounding word whose
  referent is shown in the image, so that the picture and the pun refer to each other, for
  instance Chinese 鸭 for 呀, 雨我无瓜 for 与我无关, or 方 for 慌.

Do not count as a metaphor:
- ordinary co-occurrence or overlap of objects, without identity fusion.
- decoration, generic typography, or coincidental visual similarity.
- a person simply appearing next to an object or an animal.
- reaction images: a person, animal or character whose expression is used to show the poster's
  own feeling, even when it "speaks" through a caption.
- a caption that simply describes the situation the image depicts ("when you ...").
- slogans, exaggeration or emotional wording with no entity-level mapping and no sound-based
  substitution."""

DOMAIN_GUIDE = """If there is a metaphor, name its two domains.
The target domain is the concept the sample is really about, usually the abstract one; the
source domain is the concept used to express it, usually the concrete one. Check the direction
with the paraphrase "<target> is represented or understood as <source>". For instance, in
"time is money", the target is time and the source is money. Keep the single most salient pair
that best explains what the image is trying to say, prefer concrete grounded entities over vague
themes, and use short noun phrases in the sample's dominant language. For a homophone, follow
the datasets' convention: the target is the word actually written, the source is the word it
stands in for, for instance target 鸭 and source 呀."""

EMOTION_RULES = """Decide which emotion the image conveys to a viewer.
Judge the complete image-and-text pair, not the image alone. If only the image or only the text
carries an emotion, use that one; if the two conflict, this often signals a particularly strong
metaphorical emotion, so take the more intense of the two. For mixed cases, follow the dominant
communicative focus. Use neutral only when there is no clear affective stance, for instance
purely descriptive, informative, functional or sales-oriented content; do not fall back to
neutral when you are merely unsure, put the mass on the closest emotion instead. Humour is not
itself an emotion: decide what attitude the joke expresses, for instance mocking as disgust or
anger, self-pity as sadness, cute affection as love, and plain fun as joy."""

def _emotion_block() -> str:
    """v1 wording: '<label> means <gloss>.' one per line."""
    return emotion_block(HUB_LABELS, bullet="- ")


def build_reader_prompt(ocr_text: Optional[str] = None) -> str:
    """The merged reader prompt. Readers never see any gold field."""
    text_line = f'\nThe text appearing in the image is: "{ocr_text}"\n' if ocr_text else ""
    return f"""You are annotating one metaphorical image sample.
{text_line}
Emotion categories you can choose from:
{_emotion_block()}

{METAPHOR_GUIDE}

{PATHWAY_DEFINITIONS}

{DOMAIN_GUIDE}

{EMOTION_RULES}

Answer the following in order, as fields of one JSON object:

1) "literal_caption": initial visual perception only, no metaphor or emotion analysis. Describe
   the key visual elements that are necessary to understand the image, together with any text
   shown. Do not interpret, and do not use evaluative words such as "exhausted", "ironic" or
   "heartwarming".
2) "literal_emotion": taking the scene completely at face value, with no figurative reading at
   all, which single emotion category does it depict?
3) "literal_scene_stands_alone": true if the scene, read literally, is still a coherent and
   meaningful situation on its own; false if it only makes sense once read figuratively.
4) "is_metaphor": true or false, following the guideline above.
5) "metaphor_mechanism": one of graphic_fusion, graphic_substitution, shape_borrowing,
   personification, symbolic_transformation, text_grounded_mapping, homophone, or "" if there
   is no metaphor.
6) "metaphor_path": one of direct, sequential or parallel, or "" if there is no metaphor.
7) "target_domain" and "source_domain": the two domains, or "" if there is no metaphor.
8) "mapping_explanation": one sentence of the form "<target> is understood as <source> because
   ...", or "" if there is no metaphor.
9) "emotion_distribution": the emotion the image conveys, as a probability distribution over the
   categories listed above, using the same names. Values are non-negative and sum to 1. Spread
   the mass only when the image is genuinely ambiguous.
10) "confidence": your confidence in the distribution, between 0 and 1.

Output JSON only in this format, and do not output any other tags:
{{"literal_caption": "...", "literal_emotion": "...", "literal_scene_stands_alone": true,
 "is_metaphor": true, "metaphor_mechanism": "...", "metaphor_path": "...",
 "target_domain": "...", "source_domain": "...", "mapping_explanation": "...",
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
