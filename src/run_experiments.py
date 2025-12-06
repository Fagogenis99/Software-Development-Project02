# src/run_experiments.py
from __future__ import annotations

import sys
import subprocess
import shlex
from pathlib import Path
from typing import Dict, List, Any



# -------------------------------------------------------------
# Helper: run a shell command and print its output
# -------------------------------------------------------------
def run_cmd(cmd: str) -> subprocess.CompletedProcess:
    """
    Run a shell command (string), print stdout/stderr, and return the CompletedProcess.
    Raises RuntimeError if returncode != 0.
    """
    print("\n[run_cmd] Running:")
    print("  ", cmd)
    result = subprocess.run(
        shlex.split(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # Print stdout and stderr (so you see training logs, etc.)
    if result.stdout:
        print(result.stdout, end="")
    if result.stderr:
        print(result.stderr, end="")

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed with return code {result.returncode}: {cmd}"
        )

    return result


# -------------------------------------------------------------
# Helper: parse metrics from output file of nlsh_search
# -------------------------------------------------------------
def parse_metrics_from_output(path: str | Path) -> Dict[str, float]:
    """
    Διαβάζει το output αρχείο (όπως output_demo.txt) και εξάγει:

      Average AF: ...
      Recall@N: ...
      QPS: ...
      tApproximateAverage: ...
      tTrueAverage: ...

    Επιστρέφει dict:
      { "AF": ..., "Recall": ..., "QPS": ..., "tApprox": ..., "tTrue": ... }
    """
    path = Path(path)
    AF = Recall = QPS = tApprox = tTrue = None

    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Average AF:"):
                # Example: "Average AF: 1.0"
                AF = float(line.split(":")[1].strip())
            elif line.startswith("Recall@N:"):
                Recall = float(line.split(":")[1].strip())
            elif line.startswith("QPS:"):
                QPS = float(line.split(":")[1].strip())
            elif line.startswith("tApproximateAverage:"):
                tApprox = float(line.split(":")[1].strip())
            elif line.startswith("tTrueAverage:"):
                tTrue = float(line.split(":")[1].strip())

    if None in (AF, Recall, QPS, tApprox, tTrue):
        raise ValueError(
            f"Could not parse all metrics from {path} "
            f"(AF={AF}, Recall={Recall}, QPS={QPS}, "
            f"tApprox={tApprox}, tTrue={tTrue})"
        )

    return {
        "AF": AF,
        "Recall": Recall,
        "QPS": QPS,
        "tApprox": tApprox,
        "tTrue": tTrue,
    }


# -------------------------------------------------------------
# List of experiments
# -------------------------------------------------------------

EXPERIMENTS: List[Dict[str, Any]] = [
    # MNIST – baseline (αυτό που ήδη έτρεξες)
    {
        "name": "mnist_n2000_b8_k10",
        "data_type": "mnist",
        "data_root": "./data",
        "n": 2000,
        "k": 10,
        "blocks": 8,
        "epochs": 10,
        "index_dir": "indices/exp_mnist_n2000_b8_k10",
        "output_file": "output_exp_mnist_n2000_b8_k10.txt",
    },
    {
        "name": "mnist_n2000_b16_k10",
        "data_type": "mnist",
        "data_root": "./data",
        "n": 2000,
        "k": 10,
        "blocks": 16,
        "epochs": 10,
        "index_dir": "indices/exp_mnist_n2000_b16_k10",
        "output_file": "output_exp_mnist_n2000_b16_k10.txt",
    },
    {
        "name": "mnist_n2000_b32_k10",
        "data_type": "mnist",
        "data_root": "./data",
        "n": 2000,
        "k": 10,
        "blocks": 32,
        "epochs": 10,
        "index_dir": "indices/exp_mnist_n2000_b32_k10",
        "output_file": "output_exp_mnist_n2000_b32_k10.txt",
    },

    # SIFT – baseline + variations στον αριθμό blocks
    {
        "name": "sift_n20000_b32_k10",
        "data_type": "sift",
        "data_root": "./data/SIFT/sift",
        "n": 20000,
        "k": 10,
        "blocks": 32,
        "epochs": 10,
        "index_dir": "indices/exp_sift_n20000_b32_k10",
        "output_file": "output_exp_sift_n20000_b32_k10.txt",
    },
    {
        "name": "sift_n20000_b64_k10",
        "data_type": "sift",
        "data_root": "./data/SIFT/sift",
        "n": 20000,
        "k": 10,
        "blocks": 64,
        "epochs": 10,
        "index_dir": "indices/exp_sift_n20000_b64_k10",
        "output_file": "output_exp_sift_n20000_b64_k10.txt",
    },
    {
        "name": "sift_n20000_b128_k10",
        "data_type": "sift",
        "data_root": "./data/SIFT/sift",
        "n": 20000,
        "k": 10,
        "blocks": 128,
        "epochs": 10,
        "index_dir": "indices/exp_sift_n20000_b128_k10",
        "output_file": "output_exp_sift_n20000_b128_k10.txt",
    },
]


# -------------------------------------------------------------
# Main loop over experiments
# -------------------------------------------------------------
def main():
    results: List[Dict[str, Any]] = []

    python_exe = sys.executable  # path στο τρέχον python (το venv σου)

    for exp in EXPERIMENTS:
        name = exp["name"]
        data_type = exp["data_type"]
        data_root = exp["data_root"]
        n = exp["n"]
        k = exp["k"]
        blocks = exp["blocks"]
        epochs = exp["epochs"]
        index_dir = exp["index_dir"]
        output_file = exp["output_file"]

        print(f"\n==================== EXPERIMENT: {name} ====================\n")

        # 1) Build index (nlsh_build)
        cmd_build = (
            f"{python_exe} -m src.nlsh_build "
            f"-d {data_root} "
            f"-type {data_type} "
            f"-i {index_dir} "
            f"--n {n} "
            f"--k {k} "
            f"--blocks {blocks} "
            f"--epochs {epochs} "
            f"--batch-size 256 "
            f"--lr 0.001"
        )

        run_cmd(cmd_build)

        # 2) Search + evaluate (nlsh_search)
        cmd_search = (
            f"{python_exe} -m src.nlsh_search "
            f"-i {index_dir} "
            f"-o {output_file}"
        )

        run_cmd(cmd_search)

        # 3) Parse metrics from the output file
        metrics = parse_metrics_from_output(output_file)
        print(f"[experiment {name}] Metrics: {metrics}")

        # Store experiment config + metrics για summary
        results.append(
            {
                "name": name,
                "data_type": data_type,
                "n": n,
                "k": k,
                "blocks": blocks,
                **metrics,
            }
        )

    # ---------------------------------------------------------
    # Summary table
    # ---------------------------------------------------------
    print("\n==================== SUMMARY ====================")
    header = (
        "Name                      "
        "Data   "
        "n        "
        "k    "
        "blocks  "
        "AF       "
        "Recall   "
        "QPS        "
        "tApprox    "
        "tTrue     "
    )
    print(header)
    print("-" * len(header))

    for r in results:
        print(
            f"{r['name']:<25}"
            f"{r['data_type']:<7}"
            f"{r['n']:<8d}"
            f"{r['k']:<5d}"
            f"{r['blocks']:<8d}"
            f"{r['AF']:<9.3f}"
            f"{r['Recall']:<9.3f}"
            f"{r['QPS']:<11.2f}"
            f"{r['tApprox']:<10.5f}"
            f"{r['tTrue']:<10.5f}"
        )


if __name__ == "__main__":
    main()
