from __future__ import annotations
import sys
import subprocess
from pathlib import Path
from typing import Dict, List


def run_cmd(cmd: List[str]) -> None:
    """Run a subprocess command and stream its output."""
    print("\n[run_cmd] Running:")
    print("  ", " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_metrics_from_output(output_path: Path) -> Dict[str, float]:
    """
    Διαβάζει το output αρχείο του nlsh_search και βρίσκει τις γραμμές:
      - Average AF:
      - Recall@N:
      - QPS:
      - tApproximateAverage:
      - tTrueAverage:

    Επιστρέφει ένα dict με αυτά τα νούμερα (float).
    """
    metrics = {
        "AF": None,
        "Recall": None,
        "QPS": None,
        "tApprox": None,
        "tTrue": None,
    }

    with output_path.open("r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Average AF:"):
                metrics["AF"] = float(line.split(":")[1].strip())
            elif line.startswith("Recall@N:"):
                metrics["Recall"] = float(line.split(":")[1].strip())
            elif line.startswith("QPS:"):
                metrics["QPS"] = float(line.split(":")[1].strip())
            elif line.startswith("tApproximateAverage:"):
                metrics["tApprox"] = float(line.split(":")[1].strip())
            elif line.startswith("tTrueAverage:"):
                metrics["tTrue"] = float(line.split(":")[1].strip())

    # μικρός έλεγχος ότι τα βρήκαμε όλα
    missing = [k for k, v in metrics.items() if v is None]
    if missing:
        raise ValueError(
            f"Could not parse all metrics from {output_path}. Missing: {missing}"
        )

    return metrics


def run_one_experiment(cfg: Dict) -> Dict:
    """
    Τρέχει ΕΝΑ πείραμα:
      1) χτίζει index με nlsh_build
      2) τρέχει nlsh_search
      3) διαβάζει metrics από το output file
    """
    name = cfg["name"]
    data_root = cfg["data_root"]
    data_type = cfg["data_type"]
    n = cfg["n"]
    k = cfg["k"]
    blocks = cfg["blocks"]
    epochs = cfg["epochs"]
    batch_size = cfg.get("batch_size", 256)
    lr = cfg.get("lr", 1e-3)

    index_dir = Path(cfg["index_dir"])
    output_file = Path(cfg["output_file"])

    # 1) Build index
    build_cmd = [
        sys.executable,
        "-m",
        "src.nlsh_build",
        "-d", data_root,
        "-type", data_type,
        "-i", str(index_dir),
        "--n", str(n),
        "--k", str(k),
        "--blocks", str(blocks),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--lr", str(lr),
    ]

    print(f"\n==================== EXPERIMENT: {name} ====================")
    run_cmd(build_cmd)

    # 2) Run search
    search_cmd = [
        sys.executable,
        "-m",
        "src.nlsh_search",
        "-i", str(index_dir),
        "-o", str(output_file),
    ]
    run_cmd(search_cmd)

    # 3) Parse metrics
    metrics = parse_metrics_from_output(output_file)
    print(f"[experiment {name}] Metrics: {metrics}")

    result = {
        "name": name,
        "data_type": data_type,
        "n": n,
        "k": k,
        "blocks": blocks,
        "epochs": epochs,
        "AF": metrics["AF"],
        "Recall": metrics["Recall"],
        "QPS": metrics["QPS"],
        "tApprox": metrics["tApprox"],
        "tTrue": metrics["tTrue"],
    }
    return result


def main():
    """
    Ορίζει μια λίστα από experiments και τρέχει το καθένα με τη σειρά.
    Στο τέλος τυπώνει έναν ωραίο πίνακα με τα αποτελέσματα.
    """

    experiments = [
        # ---- MNIST μικρό demo ----
        {
            "name": "mnist_n2000_b16_k10",
            "data_root": "./data",
            "data_type": "mnist",
            "n": 2000,
            "k": 10,
            "blocks": 16,
            "epochs": 10,
            "index_dir": "indices/exp_mnist_n2000_b16_k10",
            "output_file": "output_exp_mnist_n2000_b16_k10.txt",
        },

        # ---- SIFT demo ----
        {
            "name": "sift_n20000_b64_k10",
            "data_root": "./data/SIFT/sift",
            "data_type": "sift",
            "n": 20000,
            "k": 10,
            "blocks": 64,
            "epochs": 10,
            "index_dir": "indices/exp_sift_n20000_b64_k10",
            "output_file": "output_exp_sift_n20000_b64_k10.txt",
        },

        # Μπορείς να προσθέσεις κι άλλα configs εδώ, π.χ. διαφορετικά blocks, k, epochs κλπ.
        # {
        #     "name": "mnist_n2000_b32_k10",
        #     "data_root": "./data",
        #     "data_type": "mnist",
        #     "n": 2000,
        #     "k": 10,
        #     "blocks": 32,
        #     "epochs": 10,
        #     "index_dir": "indices/exp_mnist_n2000_b32_k10",
        #     "output_file": "output_exp_mnist_n2000_b32_k10.txt",
        # },
    ]

    results = []
    for cfg in experiments:
        res = run_one_experiment(cfg)
        results.append(res)

    # Τελικός πίνακας
    print("\n==================== SUMMARY ====================")
    header = (
        f"{'Name':25s} "
        f"{'Data':6s} "
        f"{'n':8s} "
        f"{'k':4s} "
        f"{'blocks':7s} "
        f"{'AF':8s} "
        f"{'Recall':8s} "
        f"{'QPS':10s} "
        f"{'tApprox':10s} "
        f"{'tTrue':10s}"
    )
    print(header)
    print("-" * len(header))

    for r in results:
        print(
            f"{r['name']:25s} "
            f"{r['data_type']:6s} "
            f"{str(r['n']):8s} "
            f"{str(r['k']):4s} "
            f"{str(r['blocks']):7s} "
            f"{r['AF']:8.3f} "
            f"{r['Recall']:8.3f} "
            f"{r['QPS']:10.2f} "
            f"{r['tApprox']:10.5f} "
            f"{r['tTrue']:10.5f}"
        )


if __name__ == "__main__":
    main()
