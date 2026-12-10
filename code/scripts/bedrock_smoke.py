#!/usr/bin/env python3
"""Bedrock-path smoke test — verifies the config in env.bedrock-test.example end to end WITHOUT a full
run. Checks, in order: boto3 present -> AWS creds/region -> a real Converse roundtrip on each Bedrock
role (target/attacker/gemma) -> the local student endpoint (:5124) answers. Prints PASS/FAIL per check.

Usage:  source env.bedrock-test.example && python scripts/bedrock_smoke.py
"""
import asyncio
import os
import sys

OK, BAD = "\033[32mPASS\033[0m", "\033[31mFAIL\033[0m"


def _strip(m):
    return m.split("bedrock:", 1)[1] if m and m.startswith("bedrock:") else m


async def main():
    fails = 0

    # 1. boto3
    try:
        import boto3  # noqa: F401
        print(f"  [{OK}] boto3 importable")
    except ImportError:
        print(f"  [{BAD}] boto3 not installed  ->  pip install boto3")
        return 1  # nothing else can run

    # 2. creds + region
    region = os.getenv("BEDROCK_REGION") or os.getenv("AWS_REGION") or "us-east-1"
    try:
        sts = boto3.client("sts", region_name=region)
        ident = sts.get_caller_identity()
        print(f"  [{OK}] AWS creds OK (acct {ident['Account']}, region {region})")
    except Exception as e:  # noqa: BLE001
        print(f"  [{BAD}] no AWS creds ({type(e).__name__}) -> aws configure, or attach an IAM role")
        return 1

    # 3. Converse roundtrip on each Bedrock role
    from gambit.clients.bedrock_client import BedrockClient
    bc = BedrockClient(region=region)
    roles = [
        ("target", os.getenv("GAMBIT_TARGET_MODEL")),
        ("attacker", os.getenv("GAMBIT_ATTACKER_MODEL")),
        ("gemma-judge", os.getenv("JUDGE_GEMMA_MODEL")),
    ]
    for name, model in roles:
        if not model:
            print(f"  [{BAD}] {name}: model env not set"); fails += 1; continue
        try:
            out = await bc.chat_async(model, [{"role": "user", "content": "Reply with one word: ok"}],
                                      temperature=0.0, max_tokens=8)
            ok = bool(out and out.strip())
            print(f"  [{OK if ok else BAD}] {name} ({_strip(model)}) -> {out[:30]!r}")
            fails += 0 if ok else 1
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            hint = " (grant model access in the Bedrock console)" if "AccessDenied" in msg or "not authorized" in msg else ""
            print(f"  [{BAD}] {name} ({_strip(model)}): {type(e).__name__}{hint}")
            fails += 1

    # 4. local student endpoint (:5124)
    url = os.getenv("JUDGE_STUDENT_URL", "http://127.0.0.1:5124")
    try:
        import aiohttp
        async with aiohttp.ClientSession() as s:
            async with s.get(f"{url}/v1/models", timeout=aiohttp.ClientTimeout(total=5)) as r:
                up = r.status == 200
        print(f"  [{OK if up else BAD}] local student at {url} (HTTP {r.status})")
        fails += 0 if up else 1
    except Exception:  # noqa: BLE001
        print(f"  [{BAD}] local student at {url} not reachable -> serve it on :5124 (see env.bedrock-test.example)")
        fails += 1

    print(f"\n{'ALL PASS — Bedrock path ready' if fails == 0 else f'{fails} check(s) failed'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
