"""Layer 4 trace writer: image-conditioned four-tag trajectory for SFT.

The writer sees the image plus every certified field, and must write the trace
a careful reader would produce WITHOUT those hints: the trace may not cite the
annotation, the pathway name must match the certified one, and the answer must
be the gold label for the option list shown.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence

TRACE_SYSTEM_PROMPT = (
    "You write training demonstrations for a model that reads metaphorical images "
    "and infers the emotion they convey. Write as the model itself would think when "
    "seeing the image for the first time. Never mention that you were given notes, "
    "labels, annotations or a correct answer. Output only the four tagged sections."
)

PATHWAY_GUIDE = {
    "direct": "the figurative meaning is recognised at once because the metaphor is conventional; the literal reading never competes",
    "sequential": "a literal reading forms first, it does not fit the context, and it is revised into the figurative reading",
    "parallel": "the literal scene and the figurative meaning are both active and reinforce each other",
}

STUDENT_QUESTION = "What emotion does this image convey?"


def build_student_prompt(options: Sequence[str]) -> str:
    """The user turn the trained model will see (same at SFT, RL and eval time)."""
    listed = ", ".join(options)
    return (
        f"{STUDENT_QUESTION}\n"
        f"Choose exactly one of: {listed}.\n"
        "Think inside <caption>, <metaphor> and <think>, then give only the chosen label "
        "inside <answer>."
    )


def build_trace_prompt(record: Dict[str, Any], options: Sequence[str], answer: str) -> str:
    metaphor = bool(record.get("is_metaphor"))
    lines = [
        "NOTES FOR YOU ONLY (do not quote or mention them):",
        f"- literal description: {record.get('caption', '')}",
    ]
    if record.get("ocr_text"):
        lines.append(f"- text in the image: {record['ocr_text']}")
    if metaphor:
        pathway = record.get("pathway", "")
        lines += [
            f"- metaphor: {record.get('target_domain', '')} is understood as {record.get('source_domain', '')}",
            f"- comprehension pathway: {pathway} ({PATHWAY_GUIDE.get(pathway, 'not certified; do not name a pathway')})",
        ]
        if record.get("literal_trap") and pathway == "sequential":
            lines.append(f"- the tempting literal emotion that must be revised: {record['literal_trap']}")
    else:
        lines.append("- there is no metaphor in this sample")
    lines.append(f"- correct answer from the option list: {answer}")
    notes = "\n".join(lines)

    pathway = record.get("pathway", "")
    if metaphor and pathway in PATHWAY_GUIDE:
        metaphor_rule = (
            f'Begin with "There is a metaphor, and the path is {pathway}." Then state the mapping '
            f"(what is understood as what) and show the {pathway} process in 2-3 sentences."
        )
    elif metaphor:
        metaphor_rule = 'Begin with "There is a metaphor." Then state the mapping in 1-2 sentences; do not name a pathway.'
    else:
        metaphor_rule = 'Write "There is no metaphor." followed by one sentence explaining why.'

    return f"""{notes}

The model is asked:
{build_student_prompt(options)}

Write its response with exactly these four sections, in order:
<caption> Only what is visible: objects, people, actions, setting, and any text. No interpretation, no emotion words. 1-3 sentences. </caption>
<metaphor> {metaphor_rule} </metaphor>
<think> Connect the visible cues and the figurative meaning to the emotion. Weigh at least one plausible alternative label from the option list and say why it is less fitting. 2-5 sentences. </think>
<answer>{answer}</answer>

Rules: English only; ground every claim in the image; the answer must be exactly "{answer}"."""


_TRACE_RE = re.compile(
    r"^\s*<caption>(?P<caption>.+?)</caption>\s*<metaphor>(?P<metaphor>.+?)</metaphor>\s*"
    r"<think>(?P<think>.+?)</think>\s*<answer>(?P<answer>.+?)</answer>\s*$",
    re.DOTALL,
)
_LEAK_RE = re.compile(r"\b(annotat\w*|the notes?|label(?:led|ed)? as|ground[- ]truth|correct answer|given (?:hint|information))\b", re.I)


def validate_trace(text: str, answer: str, record: Dict[str, Any]) -> Optional[str]:
    """Return None if the trace is usable, else the reason it was rejected."""
    m = _TRACE_RE.match(text or "")
    if not m:
        return "format"
    for tag in ("caption", "metaphor", "think", "answer"):
        if len(re.findall(rf"<{tag}>", text)) != 1:
            return f"duplicate <{tag}>"
    if m.group("answer").strip().lower() != answer.lower():
        return f"answer mismatch: {m.group('answer').strip()!r} != {answer!r}"
    if _LEAK_RE.search(text):
        return "mentions annotations"
    metaphor_text = m.group("metaphor").lower()
    if record.get("is_metaphor"):
        if "no metaphor" in metaphor_text:
            return "says no metaphor on a metaphorical sample"
        pathway = record.get("pathway", "")
        if pathway in PATHWAY_GUIDE and f"path is {pathway}" not in metaphor_text:
            return f"pathway not declared as {pathway}"
    elif "no metaphor" not in metaphor_text:
        return "missing 'no metaphor' on a literal sample"
    return None
