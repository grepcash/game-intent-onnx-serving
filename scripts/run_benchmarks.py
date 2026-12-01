from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List


MAIN_EXPERIMENTS: List[Dict] = [
    {
        "name": "pytorch_nobatch",
        "label": "Group 1: PyTorch FP32 (No Batch)",
        "env": {
            "MODEL_BACKEND": "pytorch",
            "ENABLE_BATCHING": "false",
            "INTRA_OP_THREADS": "4",
        },
    },
    {
        "name": "ort_fp32_nobatch",
        "label": "Group 2: ORT FP32 (No Batch)",
        "env": {
            "MODEL_BACKEND": "ort_fp32",
            "ENABLE_BATCHING": "false",
            "INTRA_OP_THREADS": "4",
        },
    },
    {
        "name": "ort_int8_nobatch",
        "label": "Group 3: ORT INT8 (No Batch)",
        "env": {
            "MODEL_BACKEND": "ort_int8",
            "ENABLE_BATCHING": "false",
            "INTRA_OP_THREADS": "4",
        },
    },
    {
        "name": "ort_int8_naive_batch_w10",
        "label": "Group 4: ORT INT8 + Naive Batch (w=10ms)",
        "env": {
            "MODEL_BACKEND": "ort_int8",
            "ENABLE_BATCHING": "true",
            "ENABLE_LENGTH_BUCKETING": "false",
            "MAX_BATCH_SIZE": "16",
            "MAX_WAIT_MS": "10",
            "INTRA_OP_THREADS": "4",
        },
    },
    {
        "name": "ort_int8_bucketed_w10",
        "label": "Group 5: ORT INT8 + Bucketed Batch (w=10ms)",
        "env": {
            "MODEL_BACKEND": "ort_int8",
            "ENABLE_BATCHING": "true",
            "ENABLE_LENGTH_BUCKETING": "true",
            "MAX_BATCH_SIZE": "16",
            "MAX_WAIT_MS": "10",
            "INTRA_OP_THREADS": "4",
        },
    },
]

WAIT_SWEEP_EXPERIMENTS: List[Dict] = [
    {
        "name": "sweep_u15_nobatch",
        "label": "Wait Sweep (u=15): No Batch (w=0ms)",
        "env": {
            "MODEL_BACKEND": "ort_int8",
            "ENABLE_BATCHING": "false",
            "INTRA_OP_THREADS": "4",
        },
    },
    {
        "name": "sweep_u15_w5",
        "label": "Wait Sweep (u=15): Bucketed Batch (w=5ms)",
        "env": {
            "MODEL_BACKEND": "ort_int8",
            "ENABLE_BATCHING": "true",
            "ENABLE_LENGTH_BUCKETING": "true",
            "MAX_BATCH_SIZE": "16",
            "MAX_WAIT_MS": "5",
            "INTRA_OP_THREADS": "4",
        },
    },
    {
        "name": "sweep_u15_w10",
        "label": "Wait Sweep (u=15): Bucketed Batch (w=10ms)",
        "env": {
            "MODEL_BACKEND": "ort_int8",
            "ENABLE_BATCHING": "true",
            "ENABLE_LENGTH_BUCKETING": "true",
            "MAX_BATCH_SIZE": "16",
            "MAX_WAIT_MS": "10",
            "INTRA_OP_THREADS": "4",
        },
    },
    {
        "name": "sweep_u15_w20",
        "label": "Wait Sweep (u=15): Bucketed Batch (w=20ms)",
        "env": {
            "MODEL_BACKEND": "ort_int8",
            "ENABLE_BATCHING": "true",
            "ENABLE_LENGTH_BUCKETING": "true",
            "MAX_BATCH_SIZE": "16",
            "MAX_WAIT_MS": "20",
            "INTRA_OP_THREADS": "4",
        },
    },
]


def wait_for_health(url: str, timeout_sec: float = 60.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"Service did not become healthy at {url} within {timeout_sec}s")


def fetch_json(url: str) -> Dict:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def parse_locust_stats(stats_csv: Path) -> Dict:
    with stats_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    target = next((r for r in rows if r.get("Name") == "Aggregated"), rows[-1])
    return {
        "request_count": int(float(target["Request Count"])),
        "failure_count": int(float(target["Failure Count"])),
        "rps": round(float(target["Requests/s"]), 2),
        "avg_ms": round(float(target["Average Response Time"]), 2),
        "median_ms": round(float(target["Median Response Time"]), 2),
        "p95_ms": round(float(target["95%"]), 2),
        "p99_ms": round(float(target["99%"]), 2),
        "max_ms": round(float(target["Max Response Time"]), 2),
    }


def _start_server(root: Path, env_overrides: Dict[str, str], port: int) -> subprocess.Popen:
    env = os.environ.copy()
    env.update(
        {
            "MODEL_DIR": "artifacts/pt_model",
            "ONNX_FP32_PATH": "artifacts/onnx/model_fp32.onnx",
            "ONNX_INT8_PATH": "artifacts/onnx/model_int8.onnx",
            "TOKENIZERS_PARALLELISM": "false",
            **env_overrides,
        }
    )
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        "1",
        "--log-level",
        "warning",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    wait_for_health(f"http://127.0.0.1:{port}/health")
    return proc


def _stop_server(proc: subprocess.Popen) -> None:
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def run_one(exp: Dict, root: Path, users: int, spawn_rate: int, duration: str, port: int) -> Dict:
    proc = _start_server(root, exp["env"], port)
    try:
        csv_prefix = root / "benchmarks" / f"result_{exp['name']}"
        locust_cmd = [
            sys.executable,
            "-m",
            "locust",
            "-f",
            "benchmarks/locustfile.py",
            f"--host=http://127.0.0.1:{port}",
            "--headless",
            "-u",
            str(users),
            "-r",
            str(spawn_rate),
            "-t",
            duration,
            f"--csv={csv_prefix}",
            "--only-summary",
        ]
        print(f"\n[Run] {exp['label']} (-u {users} -r {spawn_rate} -t {duration})")
        subprocess.run(locust_cmd, cwd=str(root), check=True)
        server_metrics = fetch_json(f"http://127.0.0.1:{port}/metrics")
        locust_stats = parse_locust_stats(Path(f"{csv_prefix}_stats.csv"))
        return {
            "name": exp["name"],
            "label": exp["label"],
            "config": exp["env"],
            "locust": locust_stats,
            "server_metrics": server_metrics,
        }
    finally:
        _stop_server(proc)


def run_short_ticket_peak_probe(root: Path, port: int) -> List[Dict]:
    """Measure peak HTTP throughput on short tickets (10-15 tokens) across backends."""
    payload = json.dumps(
        {"text": "I was charged twice $9.99 on Apple Pay for my starter gems bundle."}
    ).encode("utf-8")
    configs = [
        ("peak_pytorch_nobatch", {"MODEL_BACKEND": "pytorch", "ENABLE_BATCHING": "false", "INTRA_OP_THREADS": "4"}),
        ("peak_ort_int8_nobatch", {"MODEL_BACKEND": "ort_int8", "ENABLE_BATCHING": "false", "INTRA_OP_THREADS": "4"}),
        (
            "peak_ort_int8_batch16",
            {
                "MODEL_BACKEND": "ort_int8",
                "ENABLE_BATCHING": "true",
                "ENABLE_LENGTH_BUCKETING": "true",
                "MAX_BATCH_SIZE": "16",
                "MAX_WAIT_MS": "10",
                "INTRA_OP_THREADS": "4",
            },
        ),
    ]
    out: List[Dict] = []
    for name, cfg in configs:
        proc = _start_server(root, cfg, port)
        try:
            def hit(_):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/classify",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    return json.loads(resp.read().decode("utf-8"))

            with ThreadPoolExecutor(max_workers=32) as ex:
                list(ex.map(hit, range(32)))  # warmup
                t0 = time.perf_counter()
                res = list(ex.map(hit, range(1000)))
                dt = time.perf_counter() - t0
            lats = sorted(r["latency_ms"] for r in res)
            srv = fetch_json(f"http://127.0.0.1:{port}/metrics")
            out.append(
                {
                    "name": name,
                    "qps": round(len(res) / dt, 1),
                    "avg_ms": round(sum(lats) / len(lats), 2),
                    "p99_ms": round(lats[int(0.99 * len(lats))], 2),
                    "avg_batch_size": srv["avg_batch_size"],
                }
            )
        finally:
            _stop_server(proc)
        time.sleep(1.0)
    return out


def _print_table(title: str, results: List[Dict]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Experiment':<44} | {'QPS':>7} | {'Avg(ms)':>7} | {'P50(ms)':>7} | "
        f"{'P99(ms)':>7} | {'AvgBS':>5} | {'Speedup':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        loc = r["locust"]
        srv = r["server_metrics"]
        print(
            f"{r['label']:<44} | {loc['rps']:>7.1f} | {loc['avg_ms']:>7.1f} | "
            f"{loc['median_ms']:>7.1f} | {loc['p99_ms']:>7.1f} | "
            f"{srv['avg_batch_size']:>5.2f} | {r['speedup_vs_base']:>6.2f}x"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-group + wait-window Locust benchmarks")
    parser.add_argument("--users", type=int, default=50)
    parser.add_argument("--spawn-rate", type=int, default=10)
    parser.add_argument("--duration", type=str, default="60s")
    parser.add_argument("--sweep-users", type=int, default=15)
    parser.add_argument("--sweep-duration", type=str, default="30s")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent

    main_results: List[Dict] = []
    for exp in MAIN_EXPERIMENTS:
        res = run_one(exp, root, users=args.users, spawn_rate=args.spawn_rate, duration=args.duration, port=args.port)
        main_results.append(res)
        time.sleep(2.0)

    base_rps = main_results[0]["locust"]["rps"]
    for item in main_results:
        item["speedup_vs_base"] = round(item["locust"]["rps"] / base_rps, 2)

    sweep_results: List[Dict] = []
    for exp in WAIT_SWEEP_EXPERIMENTS:
        res = run_one(
            exp,
            root,
            users=args.sweep_users,
            spawn_rate=args.sweep_users,
            duration=args.sweep_duration,
            port=args.port,
        )
        sweep_results.append(res)
        time.sleep(2.0)

    sweep_base_rps = sweep_results[0]["locust"]["rps"]
    for item in sweep_results:
        item["speedup_vs_base"] = round(item["locust"]["rps"] / sweep_base_rps, 2)

    peak_probe = run_short_ticket_peak_probe(root, port=args.port)

    summary = {
        "main_ablation": main_results,
        "wait_window_sweep": sweep_results,
        "short_ticket_peak_probe": peak_probe,
    }
    out_json = root / "benchmarks" / "benchmark_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _print_table(f"Main Ablation (-u {args.users}, {args.duration}, Mixed Lengths)", main_results)
    _print_table(f"Wait-Window Trade-off Sweep (-u {args.sweep_users}, {args.sweep_duration})", sweep_results)
    print("\n=== Short-Ticket Peak Throughput Probe (32 Concurrent Clients, 1000 Reqs) ===")
    for p in peak_probe:
        print(
            f"{p['name']:<24} | QPS={p['qps']:>7.1f} | Avg={p['avg_ms']:>5.2f}ms "
            f"| P99={p['p99_ms']:>5.2f}ms | AvgBS={p['avg_batch_size']:>5.2f}"
        )


if __name__ == "__main__":
    main()
