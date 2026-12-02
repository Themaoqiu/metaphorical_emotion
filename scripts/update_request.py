"""Fill the image digest and model revision into a job request JSON.

Usage: ECR_REPO=<account>.dkr.ecr.<region>.amazonaws.com/vla-mt \
       python scripts/update_request.py REQUEST.json DIGEST INTERNVL_REV
"""
import json
import os
import sys

path, digest, internvl_rev = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(path))
d["AlgorithmSpecification"]["TrainingImage"] = os.environ["ECR_REPO"] + "@sha256:" + digest
for ch in d["InputDataConfig"]:
    src = ch["DataSource"]["S3DataSource"]
    src["S3Uri"] = src["S3Uri"].replace("INTERNVL_REV", internvl_rev)
json.dump(d, open(path, "w"), indent=2)
