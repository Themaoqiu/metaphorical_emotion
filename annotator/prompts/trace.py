"""Layer 4 trace writer: the four-tag trajectory used as SFT supervision.

Keeps v1's cot_generator wording and tag order, with two changes:
- the writer sees the image, where v1 rationalised from text fields alone;
- the answer comes from a per-sample option list (training-time taxonomy
  randomisation), not a fixed 8-class set.

The pathway definitions and the example output are v1's, verbatim, via
annotator/prompts/style.py.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence

from .style import PATHWAY_DEFINITIONS, TRACE_EXAMPLE

TRACE_SYSTEM_PROMPT = (
    "You are an expert metaphorical image emotion analysis assistant specialized in creating "
    "natural, flowing Chain of Thought reasoning process.\n\n"
    "You will see:\n"
    "- One image\n"
    "- A question about the metaphor and emotion in that image\n"
    "- Answer options with emotion categories\n"
    "- The correct answer\n"
    "- Key information describing the image and its metaphorical content\n\n"
    "Your task:\n"
    "- Analyze the image using the provided key fields.\n"
    "- Write the reasoning as the model itself would think when seeing the image for the first "
    "time. Never mention that you were given notes, fields, labels or a correct answer.\n"
    "- Use this exact tag order in your reasoning output:\n"
    "  1) <caption></caption>: initial visual perception only, no metaphor or emotion analysis. "
    "Consistent basically with the visual content description of the image provided to you.\n"
    "  2) <metaphor></metaphor>: check whether metaphor exists based on the provided information; "
    "if yes, explain the understanding path using the pathway definitions above and keep it "
    "consistent with the given metaphor_path when provided; if not, output 'There is no metaphor', "
    "then also give a simple explanation in 1 sentence.\n"
    f"{PATHWAY_DEFINITIONS}\n\n"
    "  3) <think></think>: deeper reasoning that combines visual clues and metaphor judgment for "
    "image's emotion analyse.\n"
    "  4) <answer></answer>: final answer as one emotion label from options.\n"
    "- Keep the reasoning natural, but concise and evidence-based.\n"
    "- Use English only.\n\n"
    "Example Output Style:\n"
    f"{TRACE_EXAMPLE}\n\n"
    "Output only these four tags in this order, and do not output any other tags."
)

PATHWAY_GUIDE = {
    "direct": "the figurative meaning is recognised at once because the metaphor is conventional; the literal reading never competes",
    "sequential": "a literal reading forms first, it does not fit the context, and it is revised into the figurative reading",
    "parallel": "the literal scene and the figurative meaning are both active and reinforce each other",
}

STUDENT_QUESTION = "What emotion is expressed in this image?"

def build_student_prompt(options: Sequence[str]) -> str:
    """The user turn the trained model sees, in v1's inference wording.

    v1 fixed the option set at eight emotions; here it is the per-sample set
    drawn by the taxonomy randomisation, so one model can be asked in whichever
    label system a benchmark uses.
    """
    listed = ", ".join(options[:-1]) + " and " + options[-1] if len(options) > 1 else options[0]
    return (
        f"{STUDENT_QUESTION}\n\n"
        "Please analyze the image emotion carefully by identifying key elements and metaphor in "
        "the image within `<caption> </caption>`, `<metaphor> </metaphor>`, `<think> </think>` "
        "tags then conduct deep analysis and reasoning to arrive at your answer to the question, "
        f"finally provide only the single emotion(among {listed}) within the `<answer> </answer>` "
        "tags. Follow the format specified in the instructions."
    )


def build_trace_prompt(record: Dict[str, Any], options: Sequence[str], answer: str) -> str:
    """User turn for the writer, laid out like v1's USER_PROMPT_TEMPLATE."""
    metaphor = bool(record.get("is_metaphor"))
    pathway = record.get("pathway", "")

    known = [f"The image's visual content is: {record.get('caption', '')}."]
    if record.get("ocr_text"):
        known.append(f"The text appearing in the image is: {record['ocr_text']}.")
    if metaphor:
        known.append("This image is a metaphorical image.")
        if record.get("target_domain") or record.get("source_domain"):
            known.append(
                f"In this metaphor, the target domain is: {record.get('target_domain', '')}. "
                f"The source domain is: {record.get('source_domain', '')}."
            )
        if pathway in PATHWAY_GUIDE:
            known.append(f"Its metaphor understanding path is {pathway}.")
        if record.get("literal_trap") and pathway == "sequential":
            known.append(
                "Read literally, the image first suggests "
                f"{record['literal_trap']}, which has to be revised."
            )
    else:
        known.append("This image does not contain metaphorical content.")

    options_text = "\n".join(
        f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options)
    )
    return (
        f"A user may ask the following question about this image: {STUDENT_QUESTION}\n\n"
        f"Answer Options:\n{options_text}\n\n"
        f"Correct emotion category: {answer}\n\n"
        "Use the following information to understand the image and its metaphorical meaning:\n"
        + "\n".join(known)
        + "\n\nTask: Generate a natural, conversational chain of thought for metaphorical "
        "image's emotion analysis. Use exactly these tags in order: <caption>, <metaphor>, "
        f"<think>, <answer>. The answer must be exactly \"{answer}\"."
    )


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
