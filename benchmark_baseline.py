import csv
import os
import time
from ids_engine import AdaptiveIDSEngine, FEATURES
from cli import calc_metrics


def static_rule_predict(clean_row, engine):
    """
    Static Single-Threshold Rule Baseline (Milestone 2 Section 5.4).
    Mimics conventional fixed firewall packet-rate, byte-rate, or privileged-port
    rules without adaptive weighting or probability scoring.
    Returns 1.0 (Threat) or 0.0 (Benign).
    """
    dst_port = engine._clean_number(clean_row.get("Destination Port"))
    pkts_per_sec = engine._clean_number(clean_row.get("Flow Packets/s"))
    bytes_per_sec = engine._clean_number(clean_row.get("Flow Bytes/s"))
    fwd_pkts = engine._clean_number(clean_row.get("Total Fwd Packets"))

    # Fixed single-threshold triggers:
    # Flags high packet velocity (> 10,000 pkts/s), high byte velocity (> 1,000,000 B/s),
    # or single-packet probes hitting privileged ports (<= 1024).
    if pkts_per_sec > 10000.0:
        return 1.0
    if bytes_per_sec > 1000000.0:
        return 1.0
    if 0 < dst_port <= 1024 and fwd_pkts <= 2:
        return 1.0
    return 0.0


def run_comparison(csv_path, limit=None, use_frozen_weights=True):
    """
    Evaluates both the Static Single-Threshold Baseline and IDSPY on the exact
    same preprocessed CIC-IDS2017 CSV rows and prints a side-by-side Table I report.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    engine = AdaptiveIDSEngine()

    baseline_stats = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "elapsed": 0.0}
    idspy_stats = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "uncertain": 0, "elapsed": 0.0}

    # Pre-load and clean rows so both models receive identical preprocessed inputs
    preprocessed_rows = []
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        reader.fieldnames = [h.strip() for h in reader.fieldnames]
        for idx, row in enumerate(reader):
            if limit and idx >= limit:
                break
            clean_row = {k.strip(): v for k, v in row.items() if k}
            raw_label = clean_row.get("Label", "UNKNOWN").strip()
            if raw_label == "UNKNOWN":
                continue
            actual_threat = 0.0 if raw_label.upper() == "BENIGN" else 1.0
            preprocessed_rows.append((clean_row, actual_threat))

    total_rows = len(preprocessed_rows)
    if total_rows == 0:
        print("[ERROR] No labeled rows found in CSV.")
        return

    # 1. Evaluate Static Single-Threshold Baseline
    t0 = time.time()
    for clean_row, actual in preprocessed_rows:
        pred = static_rule_predict(clean_row, engine)
        if actual == 1.0 and pred == 1.0:
            baseline_stats["tp"] += 1
        elif actual == 0.0 and pred == 1.0:
            baseline_stats["fp"] += 1
        elif actual == 0.0 and pred == 0.0:
            baseline_stats["tn"] += 1
        elif actual == 1.0 and pred == 0.0:
            baseline_stats["fn"] += 1
    baseline_stats["elapsed"] = round(time.time() - t0, 4)

    # 2. Evaluate IDSPY Adaptive Sigmoid Engine
    t1 = time.time()
    for clean_row, actual in preprocessed_rows:
        norm_vec = engine._normalize_features(clean_row)
        prob = engine.predict_probability(norm_vec)
        classification = engine.classify_score(prob)

        if classification == "UNCERTAIN":
            idspy_stats["uncertain"] += 1

        # Only >= 70% ('THREAT') counts as an automated alert; 40-69% ('UNCERTAIN')
        # is treated as a non-alert pending human review.
        pred = 1.0 if classification == "THREAT" else 0.0

        if actual == 1.0 and pred == 1.0:
            idspy_stats["tp"] += 1
        elif actual == 0.0 and pred == 1.0:
            idspy_stats["fp"] += 1
        elif actual == 0.0 and pred == 0.0:
            idspy_stats["tn"] += 1
        elif actual == 1.0 and pred == 0.0:
            idspy_stats["fn"] += 1

        # Optional online calibration step (occurs strictly AFTER scoring)
        if not use_frozen_weights:
            wrong = (actual == 1.0 and classification != "THREAT") or (
                actual == 0.0 and classification == "THREAT"
            )
            if wrong or classification == "UNCERTAIN":
                engine.adapt_weights(norm_vec, actual, prob)

    idspy_stats["elapsed"] = round(time.time() - t1, 4)

    base_m = calc_metrics(baseline_stats)
    ids_m = calc_metrics(idspy_stats)

    print("\n" + "=" * 72)
    print(f"BENCHMARK COMPARISON ({total_rows:,} Labeled Flows | Mode: {'Frozen Weights' if use_frozen_weights else 'Online SGD'})")
    print("=" * 72)
    print(f"{'Metric':<24} {'Static Baseline':<18} {'IDSPY (Adaptive)':<18} {'M2 Target'}")
    print("-" * 72)
    print(f"{'Accuracy':<24} {base_m['accuracy']:>6.2f}%{'':<11} {ids_m['accuracy']:>6.2f}%{'':<11} >= 85.0%")
    print(f"{'Recall (Detection)':<24} {base_m['recall']:>6.2f}%{'':<11} {ids_m['recall']:>6.2f}%{'':<11} Maximize")
    print(f"{'Precision':<24} {base_m['precision']:>6.2f}%{'':<11} {ids_m['precision']:>6.2f}%{'':<11} Maximize")
    print(f"{'F1-Score':<24} {base_m['f1']:>6.2f}%{'':<11} {ids_m['f1']:>6.2f}%{'':<11} > Baseline")
    print(f"{'False Positive Rate':<24} {base_m['fpr']:>6.2f}%{'':<11} {ids_m['fpr']:>6.2f}%{'':<11} <= 15.0%")
    print(f"{'Measured Latency (s)':<24} {baseline_stats['elapsed']:>6.2f}s{'':<11} {idspy_stats['elapsed']:>6.2f}s{'':<11} < 300.0s")
    print("-" * 72)
    print(f"IDSPY Uncertain Flows Flagged for Human Review (40-69%): {idspy_stats['uncertain']:,}")
    print("=" * 72)


if __name__ == "__main__":
    path = input("Enter path to CIC-IDS2017 CSV file: ").strip().strip('"')
    lim_input = input("Row limit (press Enter for full file): ").strip()
    lim = int(lim_input) if lim_input.isdigit() else None
    mode_input = input("Use frozen model_weights.json without online updates? (Y/n): ").strip().lower()
    frozen = mode_input != "n"
    run_comparison(path, limit=lim, use_frozen_weights=frozen)