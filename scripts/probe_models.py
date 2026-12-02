"""Probe which gateway models accept image input. Reads GPT_BASE_URL / GPT_API_KEY from env."""
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw

# Red background, white "SAD": a model that really sees the image names both.
img = Image.new("RGB", (160, 80), (200, 30, 30))
ImageDraw.Draw(img).text((55, 30), "SAD", fill=(255, 255, 255))
buf = io.BytesIO()
img.save(buf, "PNG")
data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

base = os.environ["GPT_BASE_URL"].rstrip("/")
key = os.environ["GPT_API_KEY"]
models = sys.argv[1:]

for model in models:
    body = {
        "model": model,
        "max_completion_tokens": 300,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": "What word is written in the image and what is the background color? Answer in under 8 words."},
        ]}],
    }
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        resp = json.load(urllib.request.urlopen(req, timeout=90))
        text = (resp["choices"][0]["message"].get("content") or "").strip().replace("\n", " ")
        usage = resp.get("usage", {})
        print(f"{model:15} OK   {time.time() - t0:5.1f}s  in={usage.get('prompt_tokens')} out={usage.get('completion_tokens')}  -> {text[:70]}")
    except urllib.error.HTTPError as exc:
        print(f"{model:15} HTTP {exc.code}  {exc.read().decode(errors='ignore')[:110]}")
    except Exception as exc:
        print(f"{model:15} ERR  {type(exc).__name__}: {str(exc)[:100]}")
    sys.stdout.flush()
