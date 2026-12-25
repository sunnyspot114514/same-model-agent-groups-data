"""Stream a conservative, metadata-only derivative of private V3 call logs.

This is NOT the public_final_answer_v1 reproduction format. No prompts,
answers, provider identifiers, request payloads or arbitrary strings are emitted.
Run locally with stdout redirected to a new JSONL file; never overwrite input.
"""
import argparse
import json
import math
import sys
import hashlib

NUMERIC = ("step", "agent", "draw", "seed", "elapsed_seconds", "ledger_cny_upper")
STATUSES = {"VALID", "ENDPOINT_ERROR", "INVALID", "INVALID_FORMAT", "TRUNCATED"}
CHANNELS = {"initial", "vote", "revision", "social", "control"}
PROFILES = {"deepseek_official", "glm_zai_agent"}

def number(v):
    return type(v) in (int, float) and math.isfinite(v)

def project(record, ordinal):
    out = {"ordinal": ordinal}
    for k in NUMERIC:
        if number(record.get(k)):
            out[k] = record[k]
    for k, allowed in (("profile", PROFILES), ("channel", CHANNELS)):
        if isinstance(record.get(k), str) and record[k] in allowed:
            out[k] = record[k]
    parsed = record.get("parsed")
    if isinstance(parsed, dict):
        status = parsed.get("status")
        if isinstance(status, str) and status in STATUSES:
            out["status"] = status
    usage = record.get("usage")
    if isinstance(usage, dict):
        out["usage"] = {k: usage[k] for k in
                        ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens", "total_tokens")
                        if number(usage.get(k))}
    return out

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--audit-only", action="store_true")
    args = p.parse_args()
    digest = hashlib.sha256()
    count = 0
    with open(args.source, "rb") as f:
        for count, line in enumerate(f, 1):
            row = project(json.loads(line), count)
            data = (json.dumps(row, allow_nan=False, sort_keys=True) + "\n").encode()
            digest.update(data)
            if not args.audit_only:
                sys.stdout.buffer.write(data)
    print(json.dumps({"records": count, "derived_sha256": digest.hexdigest(),
                      "format": "metadata_only_v1"}), file=sys.stderr)

if __name__ == "__main__":
    main()
