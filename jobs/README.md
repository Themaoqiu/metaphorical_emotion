# Submitting VLA-MT jobs to the H200 queue

Submit from **puget** (`ssh puget`), not from the dev server: puget holds the
live, auto-renewed AWS SSO session. Working copy lives at
`<STAGING_DIR>/` — never under `/home`, whose root partition is full.

```bash
ssh puget
cd <STAGING_DIR>/kit
bash h200.sh whoami                 # expect account <AWS_ACCOUNT>
bash h200.sh check                  # submits a 60 s no-op and cancels it
bash h200.sh submit requests/readers-heldoutB.json "VLA-MT-readers-$(date -u +%Y%m%dT%H%M%SZ)"
bash h200.sh status <JOB_ID>
```

## Three things the stock kit gets wrong

Fixed in our copy of `h200.sh`; keep them if the kit is ever refreshed upstream.

1. **Required tags, or the submission is denied.** Without them the org service
   control policy `p-ahpdy5vv` returns `explicit deny` on `batch:SubmitServiceJob`
   — which looks like a missing permission but is tag enforcement:
   `--tags <PROJECT_TAG>,<OWNER_TAG>`
2. **But `Tags` must NOT appear in the request JSON.** Batch rejects it with
   "Tags must not be set on the serviceRequestPayload"; the CLI tags propagate to
   the SageMaker job on their own. `h200.sh` strips a payload `Tags` key.
3. **`ResourceConfig.VolumeSizeInGB` is mandatory.** Omitting it fails instantly
   with `Invalid VolumeSizeInGB: 0 GB`. Input channels are downloaded to this
   volume, so it must exceed the total channel size (our readers: Qwen 360 GB +
   InternVL 74 GB -> 1000 GB).

Also: puget's system `aws` is 2.27, which has no `batch submit-service-job`.
`h200.sh` uses the 2.38.1 CLI already installed under
`<CLI_DIR>/`, and reads `~/.aws/config` (the live
SSO session) rather than the kit's bundled profile file.

## Layout

| What | Where |
|---|---|
| S3 root | `<S3_ROOT>/` |
| Model weights | `models/<name>/<hf-revision-sha>/` |
| Job inputs | `inputs/<job>/` (`input.jsonl` + `images/`, paths rewritten to the channel) |
| Checkpoints (resumable output) | `checkpoints/<job>/` |
| Image | `<AWS_ACCOUNT>.dkr.ecr.us-west-2.amazonaws.com/vla-mt`, referenced by digest |
| Staging disk on puget | `<STAGING_DIR>/` (~270 GB free; `/` is full) |

`stage_model.sh <hf_repo> <name>` downloads a model at a pinned revision to
`/data`, uploads it to S3, verifies the object count matches, then deletes the
local copy.

## Resuming

The entrypoint skips `(uid, reader)` pairs already present in the checkpoint
JSONL, and vLLM output is written in chunks of 64. After a spot interruption,
resubmit with a **new job name** but the **same** `CheckpointConfig.S3Uri`.

## Before submitting a job with a new model

"Supports vLLM" on a model card does not mean any vLLM build works. Both readers
failed to load weights on the first GPU job, each for a different reason, and
both were findable without a GPU:

| Model | Failure | Cause |
|---|---|---|
| InternVL3_5-38B-**Flash** | `no module or parameter named 'mlp2'` | the Flash variant adds a second pixel-shuffle module (ViR) that vLLM's `InternVLChatModel` does not implement. Its own card says to prefer the suffix-less version |
| Qwen3.8-Flash-Next | `weights were not initialized from checkpoint: ...mlp_hyper_connection...` | the `vllm/models/qwen4_exp/` package (with `hyperconnection.py`) exists only on main; no tagged release has it, and `:latest` is the same digest as `:v0.34.0` |

Two checks that take minutes and need no GPU:

```bash
# 1. Do the checkpoint's top-level modules match what the implementation knows?
python3 -c 'import json,collections; w=json.load(open("model.safetensors.index.json"))["weight_map"]; print(collections.Counter(k.split(".")[0] for k in w))'

# 2. Does the image's vLLM actually implement them?
docker run --rm --entrypoint python3 $IMAGE -c "
import inspect
from vllm.model_executor.models.internvl import InternVLChatModel as M
src = inspect.getsource(M); print('mlp1:', src.count('mlp1'), 'mlp2:', src.count('mlp2'))"
```

Only the model's `config.json` and `model.safetensors.index.json` are needed for
check 1, so pull just those two files from S3. `scripts/weight_check.py` attempts
a fuller meta-device diff, but vLLM refuses to build a `ModelConfig` without a
GPU, so the source-vs-index comparison above is the usable form on puget.

A new model therefore needs its vLLM support confirmed **on the exact image
digest** before a job is submitted; a failed load costs a full node allocation
(~4 min of 8xH200 plus the 434 GB channel download).

### Also exercise the inference path, not just loading

Loading correctly is not enough: the next run died at generation time with
`VLLMValidationError: Cannot load local files without --allowed-local-media-path`,
because images are handed to vLLM as `file://` paths from the mounted channel.
The failing component can be driven directly, on CPU, in seconds:

```bash
docker run --rm -v /some/dir:/e2e --entrypoint python3 $IMAGE -c "
from vllm.multimodal.utils import MediaConnector
try: MediaConnector().fetch_image('file:///e2e/img.png')
except Exception as e: print('without allowlist ->', type(e).__name__)
print('with allowlist ->', MediaConnector(allowed_local_media_path='/e2e').fetch_image('file:///e2e/img.png').size)"
```

`VllmBackend` sets `allowed_local_media_path` from `MEDIA_ROOT` (default
`/opt/ml/input/data`), scoped to the mounted channels rather than the whole
filesystem.
