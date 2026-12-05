"""
FlashInfer-Bench Modal Cloud Benchmark Runner.

Reads the solution source files locally (pure file I/O — deliberately *no*
``flashinfer_bench`` import on the host) and ships them to Modal, where the
solution is packed and benchmarked on an NVIDIA B200. Keeping the import off the
host is what lets ``modal run`` work on macOS without any Linux/GPU-only deps or
import shims — see MODAL_RUNBOOK.md.

Setup (one-time):
    pip install modal
    modal setup
    modal volume create flashinfer-trace
    modal volume put flashinfer-trace <dataset>/definitions /definitions
    modal volume put flashinfer-trace <dataset>/workloads   /workloads
    modal volume put flashinfer-trace <dataset>/solutions   /solutions
    modal volume put flashinfer-trace <dataset>/blob        /blob

Run:
    modal run gdn_prefill/scripts/run_modal.py                       # all workloads
    modal run gdn_prefill/scripts/run_modal.py --run-baseline        # official FlashInfer baseline
    modal run gdn_prefill/scripts/run_modal.py --workload-uuid <id>  # one workload
"""

from __future__ import annotations

from pathlib import Path

try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib

import modal

PROJECT_ROOT = Path(__file__).parent.parent

app = modal.App("flashinfer-bench")

trace_volume = modal.Volume.from_name("flashinfer-trace", create_if_missing=True)
TRACE_SET_PATH = "/data"

# The contest's CUDA 13.2 CI image — the same toolchain (nvcc, CUTLASS, headers)
# the official grader uses (see docker/Dockerfile). Our kernels use CUDA 13 syntax
# (e.g. `__block_size__`, `__grid_constant__`), so a CUDA 12.x image can't compile
# them. flashinfer_bench builds each solution in a *spawned* worker process; that
# worker inherits the container env but the CI image doesn't expose CUDA to it, so
# we set CUDA_HOME (lets tvm-ffi find nvcc at $CUDA_HOME/bin/nvcc) and register the
# CUDA libs with ldconfig (lets the runtime `libcudart.so` preload resolve).
# Without these the worker fails with COMPILE_ERROR.
image = (
    modal.Image.from_registry("flashinfer/flashinfer-ci-cu132", add_python=None)
    .run_commands(
        # Modal needs `python` on PATH; the CI image ships `python3`.
        "ln -sf $(command -v python3) /usr/local/bin/python",
        # Make libcudart.so resolvable for any process (incl. the spawn worker).
        "printf '/usr/local/cuda/lib64\\n/usr/local/cuda/targets/x86_64-linux/lib\\n'"
        " > /etc/ld.so.conf.d/cuda.conf && ldconfig",
    )
    .pip_install(
        "pandas",
        "huggingface_hub",
        "git+https://github.com/flashinfer-ai/flashinfer-bench.git",
    )
    .pip_install("cupti-python")
    .env({"CUDA_HOME": "/usr/local/cuda"})
)


def read_source_files() -> dict[str, str]:
    """Read config.toml + solution source files into a ``{relpath: content}`` dict.

    Pure file I/O; intentionally imports nothing from flashinfer_bench so this
    module imports cleanly on macOS when ``modal run`` loads it locally.
    """
    config_path = PROJECT_ROOT / "config.toml"
    with open(config_path, "rb") as f:
        config = tomllib.load(f)

    language = config["build"]["language"]
    # An explicit `source_dir` in [build] overrides the language->dir default,
    # letting parallel solutions (e.g. solution/cutedsl) coexist with the main one.
    rel_source_dir = config["build"].get("source_dir") or f"solution/{language}"
    source_dir = PROJECT_ROOT / rel_source_dir
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    files = {"config.toml": config_path.read_text()}
    for src in sorted(source_dir.rglob("*")):
        if src.is_file() and "__pycache__" not in src.parts:
            rel = str(src.relative_to(PROJECT_ROOT))
            files[rel] = src.read_text()
    return files


@app.function(image=image, gpu="B200:1", timeout=3600, volumes={TRACE_SET_PATH: trace_volume})
def run_benchmark(
    config_toml: str,
    source_files: dict,
    workload_uuid: str = None,
    run_baseline: bool = False,
) -> dict:
    """Pack the solution (or load the official FlashInfer baseline) and benchmark on B200.

    Uses single-process ``DefaultEvaluator`` (matching ``run_local_fast.py``) with CUPTI
    so all 100 workloads finish fast with microsecond precision.
    """
    import ctypes

    ctypes.CDLL("libcudart.so", mode=ctypes.RTLD_GLOBAL)

    import torch
    from flashinfer_bench import BuildSpec, TraceSet
    from flashinfer_bench.agents import pack_solution_from_files
    from flashinfer_bench.bench.evaluators import DefaultEvaluator
    from flashinfer_bench.bench.evaluators.utils import allocate_outputs
    from flashinfer_bench.bench.utils import ResolvedEvalConfig, gen_inputs, load_safetensors
    from flashinfer_bench.compile import BuilderRegistry
    from flashinfer_bench.data import Solution

    config = tomllib.loads(config_toml)
    solution_config = config["solution"]
    build_config = config["build"]
    def_name = solution_config["definition"]

    if run_baseline:
        baseline_dir = Path(TRACE_SET_PATH) / "solutions" / "baseline" / "gdn" / def_name
        matches = sorted(baseline_dir.glob("*.json"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected 1 baseline solution in {baseline_dir}, found {len(matches)}: {matches}"
            )
        solution = Solution.model_validate_json(matches[0].read_text())
        print(f"Loaded baseline solution: {solution.name} ({solution.definition})")
    else:
        language = build_config["language"]
        rel_source_dir = build_config.get("source_dir") or f"solution/{language}"

        # Reconstruct the source tree on the worker, then pack remotely.
        workspace = Path("/workspace")
        for rel_path, content in source_files.items():
            if rel_path.startswith(f"{rel_source_dir}/"):
                out = workspace / rel_path
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(content)
        source_dir = workspace / rel_source_dir

        spec = BuildSpec(
            language=language,
            target_hardware=["cuda"],
            entry_point=build_config["entry_point"],
            destination_passing_style=build_config.get("destination_passing_style", True),
        )
        solution = pack_solution_from_files(
            path=str(source_dir),
            spec=spec,
            name=solution_config["name"],
            definition=def_name,
            author=solution_config["author"],
        )
        print(f"Packed solution: {solution.name} ({solution.definition})")

    trace_set = TraceSet.from_path(TRACE_SET_PATH)
    if solution.definition not in trace_set.definitions:
        available = ", ".join(sorted(trace_set.definitions))
        raise ValueError(f"Definition '{solution.definition}' not found. Available: {available}")

    definition = trace_set.definitions[solution.definition]
    workload_traces = trace_set.workloads.get(solution.definition, [])
    if not workload_traces:
        raise ValueError(f"No workloads found for '{solution.definition}'")

    if workload_uuid is not None:
        matches = [w for w in workload_traces if w.workload.uuid == workload_uuid]
        if not matches:
            available = ", ".join(w.workload.uuid for w in workload_traces)
            raise ValueError(
                f"Workload '{workload_uuid}' not found for definition "
                f"'{solution.definition}'. Available: {available}"
            )
        workload_traces = matches

    device = "cuda"
    repo_path = Path(TRACE_SET_PATH)
    registry = BuilderRegistry.get_instance()
    runnable_ref = registry.build_reference(definition)
    runnable = registry.build(definition, solution)
    eval_cfg = ResolvedEvalConfig()

    results = {definition.name: {}}
    try:
        for wt in workload_traces:
            wl = wt.workload
            safe_tensors = None
            if any(inp.type == "safetensors" for inp in wl.inputs.values()):
                safe_tensors = load_safetensors(definition, wl, repo_path)

            inputs = gen_inputs(definition, wl, device, safe_tensors)
            outputs_ref = allocate_outputs(definition, inputs, device)
            runnable_ref.call_destination_passing(*inputs, *outputs_ref)
            torch.cuda.synchronize()

            ev = DefaultEvaluator.evaluate(
                definition,
                runnable,
                inputs=[inputs],
                ref_outputs=[outputs_ref],
                ref_mean_latency_ms=1.0,
                cfg=eval_cfg,
                log_path="/tmp/flashinfer-bench",
                device=device,
            )
            entry = {
                "status": ev.status.value,
                "solution": solution.name,
                "axes": dict(wl.axes),
                "log": ev.log,
            }
            if ev.performance:
                entry["latency_ms"] = ev.performance.latency_ms
            if ev.correctness:
                entry["max_abs_error"] = ev.correctness.max_absolute_error
                entry["max_rel_error"] = ev.correctness.max_relative_error
            results[definition.name][wl.uuid] = entry
    finally:
        runnable.cleanup()

    return results


def print_results(results: dict):
    """Print benchmark results in a formatted way."""
    for def_name, traces in results.items():
        print(f"\n{def_name}:")
        total_us = 0.0
        passed = 0
        for workload_uuid, result in traces.items():
            status = result.get("status")
            axes = result.get("axes", {})
            t_str = (
                f" (T={axes['total_seq_len']:5d}, N={axes['num_seqs']:2d})"
                if "total_seq_len" in axes
                else ""
            )
            print(f"  Workload {workload_uuid[:8]}...{t_str}: {status}", end="")

            if result.get("latency_ms") is not None:
                us = result["latency_ms"] * 1e3
                total_us += us
                print(f" | {us:7.2f} us", end="")
            if status == "PASSED":
                passed += 1

            if result.get("max_abs_error") is not None:
                abs_err = result["max_abs_error"]
                rel_err = result.get("max_rel_error", 0)
                print(f" | abs_err={abs_err:.2e}, rel_err={rel_err:.2e}", end="")

            print()

            # For any non-passing status, dump the captured compiler/runtime log.
            if status and status != "PASSED" and result.get("log"):
                print("    --- log ---")
                for log_line in result["log"].rstrip().splitlines():
                    print(f"    {log_line}")
                print("    --- end log ---")

        print(f"\nSummary: {passed}/{len(traces)} PASSED | total = {total_us:.2f} us")


@app.local_entrypoint()
def main(workload_uuid: str = None, run_baseline: bool = False):
    """Read source files locally, then pack + benchmark on Modal.

    Pass ``--workload-uuid <uuid>`` to benchmark a single workload;
    pass ``--run-baseline`` to benchmark the official FlashInfer baseline.
    """
    config_toml = (PROJECT_ROOT / "config.toml").read_text()
    source_files = {} if run_baseline else read_source_files()

    target = "official FlashInfer baseline" if run_baseline else "local solution"
    scope = f"workload {workload_uuid}" if workload_uuid else "all workloads"
    print(f"Benchmarking {target} ({scope}) on Modal B200...")
    results = run_benchmark.remote(
        config_toml,
        source_files,
        workload_uuid=workload_uuid,
        run_baseline=run_baseline,
    )

    if not results:
        print("No results returned!")
        return

    print_results(results)
