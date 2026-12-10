#!/usr/bin/env python3
"""Serve an official checkpoint whose config the installed engine rejects, without editing the download.

    python hpc/derive_checkpoint.py /project/$USER/models/granite-4.1-8b-fp8 \
        /project/$USER/models/granite-4.1-8b-fp8-ct011

WHY (e2e V16). IBM's Granite 4.1 FP8 build was written by compressed-tensors 0.14.0.1, whose
QuantizationArgs carry scale_dtype and zp_dtype. The installed 0.11.0 forbids unknown fields, so vLLM
refused the checkpoint ("2 validation errors for QuantizationArgs", smoke job 2349235_8). Both fields
are null wherever they occur, so they say nothing an 0.11.0 config does not. Editing the downloaded
config in place would make the directory differ silently from the release, and a re-download would
silently restore the failure; a derived directory makes the difference visible in the served name.

WHAT IT DOES. Every file of SRC is symlinked into DST except config.json, which is rewritten with the
null-valued QuantizationArgs fields the installed compressed-tensors does not know removed, and
nothing else. A field that is NOT null is refused, because dropping a value would change the
quantization scheme -- the measurement. Before writing anything the patched quantization_config is
parsed by the installed vLLM, so a config that would still be refused never reaches a job.
DERIVED.json records the source, its config's sha256, the library versions and every field removed.
"""
import argparse
import copy
import hashlib
import json
import os
import sys

_ROLES = ("weights", "input_activations", "output_activations")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src", help="the downloaded checkpoint directory, left untouched")
    ap.add_argument("dst", help="the derived directory to create (must not exist)")
    args = ap.parse_args()
    src, dst = os.path.abspath(args.src), os.path.abspath(args.dst)
    if os.path.exists(dst):
        raise SystemExit("refusing: %s exists; remove it yourself if it is stale" % dst)
    raw = open(os.path.join(src, "config.json"), "rb").read()
    cfg = json.loads(raw)
    quant = cfg.get("quantization_config")
    if not isinstance(quant, dict):
        raise SystemExit("refusing: %s declares no quantization_config, so there is nothing to derive" % src)

    import compressed_tensors
    from compressed_tensors.quantization import QuantizationArgs
    known = set(QuantizationArgs.model_fields)
    removed = []
    for gname, group in sorted((quant.get("config_groups") or {}).items()):
        for role in _ROLES:
            qargs = group.get(role)
            if not isinstance(qargs, dict):
                continue
            for key in sorted(set(qargs) - known):
                if qargs[key] is not None:
                    raise SystemExit("refusing: %s.%s.%s = %r is not null, and removing a value changes "
                                     "the quantization scheme" % (gname, role, key, qargs[key]))
                del qargs[key]
                removed.append("%s.%s.%s" % (gname, role, key))
    if not removed:
        raise SystemExit("nothing to remove: every QuantizationArgs field in %s is known to "
                         "compressed-tensors %s, so serve it directly" % (src, compressed_tensors.__version__))

    import vllm
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig)
    parsed = CompressedTensorsConfig.from_config(copy.deepcopy(quant))
    scheme = {target: {role: {"type": str(getattr(a, "type", None)), "strategy": str(getattr(a, "strategy", None)),
                              "num_bits": getattr(a, "num_bits", None), "dynamic": getattr(a, "dynamic", None)}
                       for role, a in sorted(spec.items()) if hasattr(a, "num_bits")}
              for target, spec in sorted(parsed.target_scheme_map.items())}

    os.makedirs(dst)
    for name in sorted(os.listdir(src)):
        if name == "config.json" or name.startswith("."):
            continue
        os.symlink(os.path.join(src, name), os.path.join(dst, name))
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    record = {"derived_from": src, "source_config_sha256": hashlib.sha256(raw).hexdigest(),
              "removed_null_fields": removed,
              "reason": "QuantizationArgs fields unknown to the installed compressed-tensors (e2e V16)",
              "compressed_tensors": compressed_tensors.__version__, "vllm": vllm.__version__,
              "checkpoint_written_by": quant.get("version"), "parsed_scheme": scheme}
    with open(os.path.join(dst, "DERIVED.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
