"""A/B the reader prompt on one input file.

Variant 'v3' = current prompt minus the directed-at emotion boundaries block;
variant 'v4' = current prompt as-is. Writes layer2_gpt.<variant>.jsonl.
"""
import json
import sys

sys.path.insert(0, ".")
import annotator.prompts.reader as R  # noqa: E402
from annotator.config import PipelineConfig, load_dotenv  # noqa: E402
from annotator.layers import layer2_read  # noqa: E402

inp, out_dir, variant = sys.argv[1], sys.argv[2], sys.argv[3]
load_dotenv(".env")
marker = "\n  - Ask WHO or WHAT the emotion is directed at."
if variant == "v3":
    assert marker in R.EMOTION_RULES, "directed-at block not found"
    R.EMOTION_RULES = R.EMOTION_RULES[: R.EMOTION_RULES.index(marker)]
    assert "Ask WHO" not in R.build_reader_prompt("x")
elif variant != "v4":
    raise SystemExit("variant must be v3 or v4")
reader = next(r for r in PipelineConfig().readers if r.name == "gpt")
stats = layer2_read.run(inp, f"{out_dir}/layer2_gpt.{variant}.jsonl", reader)
print(variant, json.dumps(stats))
