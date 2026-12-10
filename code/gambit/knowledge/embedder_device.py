"""Where the MiniLM utility embedder runs.

CPU by default, deliberately. The embedder is a 22M-parameter MiniLM used for experience
replay and semantic diversity - not part of the served model stack. sentence-transformers
picks CUDA whenever it is visible, and that is the wrong default here:

GAMBIT runs one PROCESS PER TASK (run_multiturn_experiment.sh launches N concurrent
`python -m gambit.cli`), while the same GPUs are already ~91% reserved by the vLLM servers
(target + gemma + student share GPU0 at util 0.45/0.28/0.18). Every task process that
touches CUDA creates its own context and allocation on top of that. With 12 concurrent
tasks it took ~45 seconds to exhaust GPU0 and kill the target engine mid-run:

    torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 300.00 MiB.
    GPU 0 has a total capacity of 79.18 GiB of which 8.44 MiB is free.
    vllm.v1.engine.exceptions.EngineDeadError

The whole job then wedged for hours with every task retrying a dead server. MiniLM on CPU
is cheap (nodes have 64 cores) and cannot contend with the servers for VRAM.

Set GAMBIT_EMBEDDER_DEVICE=cuda to override - only sensible when the GPUs are not hosting
the vLLM stack, e.g. an offline analysis box.
"""
import os


def embedder_device() -> str:
    """Torch device for the utility embedder. CPU unless explicitly overridden."""
    return (os.getenv("GAMBIT_EMBEDDER_DEVICE", "cpu") or "cpu").strip().lower()
