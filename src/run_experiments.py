import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

# --------------------------------------------------------
# Βοηθητική συνάρτηση για να τρέχουμε εντολές (python -m ...)
# --------------------------------------------------------
def run_cmd(cmd: List[str]) -> None:
    print("\n[run_cmd] Running:")
    print("  ", " ".join(cmd))
    subprocess.run(cmd, check=True)


# --------------------------------------------------------
# Διαβάζουμε τα metrics από ένα output_*.txt του nlsh_search
# --------------------------------------------------------
def parse_metrics_from_output(path: str) -> Dict[str, float]:
    """
    Περιμένουμε γραμμές τύπου:

      Average AF: 1.0
      Recall@N: 0.9
      QPS: 200.0
      tApproximateAverage: 0.004
      tTrueAverage: 0.008
    """
    metrics = {}
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Output file not found: {p}")

    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("Average AF:"):
                metrics["AF"] = float(line.split(":")[1])
            elif line.startswith("Recall@N:"):
                metrics["Recall"] = float(line.split(":")[1])
            elif line.startswith("QPS:"):
                metrics["QPS"] = float(line.split(":")[1])
            elif line.startswith("tApproximateAverage:"):
                metrics["tApprox"] = float(line.split(":")[1])
            elif line.startswith("tTrueAverage:"):
                metrics["tTrue"] = float(line.split(":")[1])

    return metrics


# --------------------------------------------------------
# Λίστα experiments
#   – κάθε entry είναι ένα dict με όλες τις παραμέτρους
# --------------------------------------------------------
EXPERIMENTS: List[Dict] = [
    # 1) MNIST, n=2000, blocks=16, k=10, sklearn backend (αυτό που ήδη κάνατε)
    {
        "name": "mnist_n2000_b16_k10_sklearn",
        "data_root": "./data",
        "data_type": "mnist",
        "n": 2000,
        "k": 10,
        "blocks": 16,
        "epochs": 10,
        "batch_size": 256,
        "lr": 1e-3,
        "index_dir": "indices/exp_mnist_n2000_b16_k10_sklearn",
        "output_file": "output_exp_mnist_n2000_b16_k10_sklearn.txt",
        "knn_backend": "sklearn",   # 🔹 Python exact k-NN
    },

    # # 2) MNIST, ίδιο setup αλλά με C++ backend (Project 1) και method = ivf
    # {
    #     "name": "mnist_n2000_b16_k10_cpp_ivf",
    #     "data_root": "./data",
    #     "data_type": "mnist",
    #     "n": 2000,
    #     "k": 10,
    #     "blocks": 16,
    #     "epochs": 10,
    #     "batch_size": 256,
    #     "lr": 1e-3,
    #     "index_dir": "indices/exp_mnist_n2000_b16_k10_cpp_ivf",
    #     "output_file": "output_exp_mnist_n2000_b16_k10_cpp_ivf.txt",
    #     "knn_backend": "cpp",       # 🔹 Χρησιμοποιούμε C++ για k-NN γράφο

    #     # ---- ρυθμίσεις Project 1 (προσαρμόζεις path αν χρειάζεται) ----
    #     "cpp_exe": "../Software-Development-Project1/search",
    #     # path προς το αρχείο MNIST που διαβάζει το C++ (έλεγξέ το στο Project 1)
    #     "cpp_data_file": "../Software-Development-Project1/data/train-images.idx3-ubyte",
    #     "cpp_data_type": "mnist",
    #     "cpp_index_file": "indices/knn_mnist_cpp.bin",
    #     "cpp_knn_method": "ivf",    # ή "lsh", "cube", "pq"
    #     # Αν θες extra flags (π.χ. -kclusters, -nprobe, ...) τα βάζεις εδώ:
    #     "cpp_extra_args": None,
    # },

    # 3) Παράδειγμα SIFT με sklearn backend (σαν αυτά που ήδη τρέξατε)
    {
        "name": "sift_n20000_b64_k10_sklearn",
        # ΠΡΟΣΟΧΗ: με το καινούριο data_pars_from_libs, για SIFT περιμένουμε
        # root = "./data/SIFT", και μέσα root/"sift"/"sift_base.fvecs"
        "data_root": "./data/SIFT",
        "data_type": "sift",
        "n": 20000,
        "k": 10,
        "blocks": 64,
        "epochs": 10,
        "batch_size": 256,
        "lr": 1e-3,
        "index_dir": "indices/exp_sift_n20000_b64_k10_sklearn",
        "output_file": "output_exp_sift_n20000_b64_k10_sklearn.txt",
        "knn_backend": "sklearn",
    },
    # Μπορείς να προσθέσεις κι άλλα experiments εδώ (διαφορετικά blocks, κτλ).
]


# --------------------------------------------------------
# Τρέχει ΕΝΑ experiment: build + search + διαβάζει metrics
# --------------------------------------------------------
def run_one_experiment(exp: Dict) -> Dict[str, float]:
    name = exp["name"]
    print("\n==================== EXPERIMENT:", name, "====================\n")

    python_exe = sys.executable  # τρέχον virtualenv python

    # 1) Build command για nlsh_build
    build_cmd: List[str] = [
        python_exe, "-m", "src.nlsh_build",
        "-d", exp["data_root"],
        "-type", exp["data_type"],
        "-i", exp["index_dir"],
        "--n", str(exp["n"]),
        "--k", str(exp["k"]),
        "--blocks", str(exp["blocks"]),
        "--epochs", str(exp["epochs"]),
        "--batch-size", str(exp["batch_size"]),
        "--lr", str(exp["lr"]),
        "--knn-backend", exp.get("knn_backend", "sklearn"),
    ]

    # Αν το backend είναι cpp, προσθέτουμε και τα αντίστοιχα flags
    if exp.get("knn_backend", "sklearn") == "cpp":
        build_cmd.extend([
            "--cpp-exe", exp["cpp_exe"],
            "--cpp-data-file", exp["cpp_data_file"],
            "--cpp-data-type", exp.get("cpp_data_type", exp["data_type"]),
            "--cpp-index-file", exp.get("cpp_index_file", "indices/knn_graph_cpp.bin"),
            "--cpp-knn-method", exp.get("cpp_knn_method", "ivf"),
        ])
        # extra args αν υπάρχουν
        if exp.get("cpp_extra_args") is not None:
            # εδώ απλά περνάμε raw λίστα strings (π.χ. ["-kclusters","64","-nprobe","5"])
            build_cmd.extend(exp["cpp_extra_args"])

    # 2) Τρέχουμε build
    run_cmd(build_cmd)

    # 3) Τρέχουμε nlsh_search
    search_cmd: List[str] = [
        python_exe, "-m", "src.nlsh_search",
        "-i", exp["index_dir"],
        "-o", exp["output_file"],
    ]
    run_cmd(search_cmd)

    # 4) Διαβάζουμε metrics
    metrics = parse_metrics_from_output(exp["output_file"])
    print(f"[experiment {name}] Metrics:", metrics)

    return metrics


# --------------------------------------------------------
# main: τρέχει ΟΛΑ τα experiments και βγάζει summary πίνακα
# --------------------------------------------------------
def main():
    summary: List[Dict] = []

    for exp in EXPERIMENTS:
        m = run_one_experiment(exp)
        row = {
            "Name": exp["name"],
            "Data": exp["data_type"],
            "n": exp["n"],
            "k": exp["k"],
            "blocks": exp["blocks"],
            "backend": exp.get("knn_backend", "sklearn"),
            "method": exp.get("cpp_knn_method", "-"),
            "AF": m.get("AF", float("nan")),
            "Recall": m.get("Recall", float("nan")),
            "QPS": m.get("QPS", float("nan")),
            "tApprox": m.get("tApprox", float("nan")),
            "tTrue": m.get("tTrue", float("nan")),
        }
        summary.append(row)

    # Εκτύπωση συνοπτικού πίνακα
    print("\n==================== SUMMARY ====================")
    header = (
        "Name".ljust(32)
        + "Data".ljust(8)
        + "n".rjust(8)
        + "k".rjust(6)
        + "blocks".rjust(8)
        + "backend".rjust(10)
        + "method".rjust(10)
        + "AF".rjust(10)
        + "Recall".rjust(10)
        + "QPS".rjust(12)
        + "tApprox".rjust(12)
        + "tTrue".rjust(12)
    )
    print(header)
    print("-" * len(header))
    for row in summary:
        print(
            row["Name"].ljust(32)
            + row["Data"].ljust(8)
            + f"{row['n']:8d}"
            + f"{row['k']:6d}"
            + f"{row['blocks']:8d}"
            + row["backend"].rjust(10)
            + row["method"].rjust(10)
            + f"{row['AF']:10.3f}"
            + f"{row['Recall']:10.3f}"
            + f"{row['QPS']:12.2f}"
            + f"{row['tApprox']:12.5f}"
            + f"{row['tTrue']:12.5f}"
        )


if __name__ == "__main__":
    main()
