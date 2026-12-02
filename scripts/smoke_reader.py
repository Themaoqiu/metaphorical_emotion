"""End-to-end smoke test: real reader prompt -> ApiBackend -> api_sync -> parser."""
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, ".")
from annotator.backends import ChatRequest, build_backend  # noqa: E402
from annotator.config import PipelineConfig, load_dotenv  # noqa: E402
from annotator.prompts.reader import READER_SYSTEM_PROMPT, build_reader_prompt, parse_reader_response  # noqa: E402

load_dotenv(".env")

# A crude "This is fine": figure smiling in a room full of flames.
out = Path("output/smoke"); out.mkdir(parents=True, exist_ok=True)
img = Image.new("RGB", (420, 260), (250, 235, 200))
d = ImageDraw.Draw(img)
for x in range(0, 420, 38):
    d.polygon([(x, 260), (x + 19, 150), (x + 38, 260)], fill=(235, 90, 20))
d.ellipse((170, 60, 250, 140), fill=(255, 220, 120))          # head
d.arc((190, 90, 230, 125), 10, 170, fill=(0, 0, 0), width=3)  # smile
d.ellipse((193, 85, 201, 93), fill=(0, 0, 0)); d.ellipse((219, 85, 227, 93), fill=(0, 0, 0))
d.rectangle((185, 140, 235, 200), fill=(120, 160, 220))       # body
d.text((150, 20), "THIS IS FINE.", fill=(0, 0, 0))
path = out / "this_is_fine.png"; img.save(path)

reader = next(r for r in PipelineConfig().readers if r.name == "gpt")
print("reader:", reader.name, reader.model, "| backend:", reader.backend)
req = ChatRequest(uid="smoke-1", prompt=build_reader_prompt("THIS IS FINE."),
                  image_path=str(path), system_prompt=READER_SYSTEM_PROMPT)
for result in build_backend(reader).generate([req]):
    raw = result["response"]
    print("uid:", result["uid"])
    if not raw:
        print("EMPTY RESPONSE"); sys.exit(1)
    parsed = parse_reader_response(raw)
    print(json.dumps(parsed, ensure_ascii=False, indent=2))
