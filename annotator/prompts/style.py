"""Wording shared with MetaThinker v1, kept verbatim so v2 prompts read the same.

The pathway definitions and emotion glosses below are copied from v1's
qa_generator (cot_generator.SYSTEM_PROMPT, meta_generator's emotion template)
and from the v1 inference template in trainer/EasyR1/examples/format_prompt/.
Reusing the exact sentences keeps the two generations of data stylistically
comparable; edit here rather than in individual prompts.
"""
from __future__ import annotations

# v1 cot_generator.SYSTEM_PROMPT / emotion_system.jinja, unchanged.
PATHWAY_DEFINITIONS = (
    "Metaphor comprehension pathways which you can choose:\n"
    "- direct: The image employs common idioms or fixed expressions, or its metaphor can be "
    "recognized at a glance without additional interpretation.\n"
    "- sequential: When reading the text sequentially and viewing the image, one first perceives "
    "the literal meaning of the picture. However, upon integrating the context and the content of "
    "the image, this literal meaning is revealed to be incorrect, and a cognitive shift is required "
    "to truly grasp the metaphorical meaning it conveys.\n"
    "- parallel: After examining the entire image, both its metaphorical and literal meanings are "
    "quite common, with roughly equal weight in comprehension. Unlike direct expressions, which only "
    "evoke one meaning (for instance, one does not think of the literal meaning when using an idiom)."
)

# v1 meta_generator emotion wording. v1 used an 8-class set; v2's hub set is the
# 10 EmoMeta classes, so joy/sadness/disgust carry v1's happiness/sorrow/hate
# wording and trust/anticipation are added from EmoMeta 3.3.
EMOTION_GLOSSES = {
    "joy": "a sense of happiness, optimism, and relaxation, embracing feelings of tranquility and ecstasy",
    "love": "a profound and positive emotional and psychological state, signifying deep and sincere "
            "affection towards individuals or entities, evoking warm attraction, intense passion, and "
            "selfless dedication, typically manifesting in interpersonal relationships such as those "
            "between family members, friends, or romantic partners",
    "trust": "the belief that someone or something is good, sincere, and honest, encompassing emotions "
             "associated with acceptance, liking, and appreciation",
    "fear": "a negative sensation that arises in the face of danger or when confronted with something "
            "frightening, encompassing worry, anxiety, panic, apprehension, and terror",
    "sadness": "the psychological state experienced when confronting negative emotions like loss and "
               "pain, marked by frustration, pensiveness, or grief",
    "disgust": "a profound aversion towards someone or something deemed unacceptable, distasteful, or "
               "unpleasant, ranging from disinterest and dislike to loathing",
    "anger": "a potent emotion that surfaces when confronted with something bad or unjust, encompassing "
             "feelings of trouble, rage, annoyance, and intense displeasure",
    "surprise": "the emotion elicited by unforeseen or sudden events, manifesting in distraction and amazement",
    "anticipation": "looking forward to something expected, encompassing interest, expectation, and "
                    "eagerness about what is to come",
    "neutral": "the picture evokes no specific emotional response",
}

# v1 cot_generator example output, kept as the style reference for traces.
TRACE_EXAMPLE = (
    "<caption>In the top panel, a monkey is thoughtfully selecting one of several ropes to climb on in "
    "a forest. In the bottom panel, a human is in a subway station, pointing at a subway map as if "
    "choosing a route or getting information.</caption>\n"
    "<metaphor>There is a metaphor, and the path is parallel. Both scenes show route selection in "
    "different worlds, linking animal movement and urban navigation. Literal and metaphorical readings "
    "are both common and equally salient.</metaphor>\n"
    "<think>The focus is comparison, not emotional drama. Both figures look focused and calm, with no "
    "strong signals of joy, fear, anger, or sadness. So neutral fits best.</think>\n"
    "<answer>neutral</answer>"
)


def emotion_block(labels, bullet: str = "- ") -> str:
    """v1 rendered the glosses as one flowing sentence per label."""
    return "\n".join(f"{bullet}{label} means {EMOTION_GLOSSES[label]}." for label in labels)
