"""Run every experiment end to end: python -m complainsense --output results"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from . import experiments as ex  # noqa: E402
from . import plots  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the ComplainSense experiments.")
    parser.add_argument("--output", default="results", help="directory for metrics and figures")
    args = parser.parse_args()
    out = Path(args.output)

    ex.set_seed()
    frame, split, dataset = ex.prepare_data()
    results = {"dataset": dataset, "baselines": ex.run_baselines(split)}
    results["lstm"], _, _ = ex.run_lstm(split)
    results["bilstm"], _, bilstm = ex.run_bilstm(split)
    results["dual_bilstm"], _ = ex.run_dual_bilstm(split, bilstm)
    results["complainsense"], _, pred_cat, pred_pri = ex.run_complainsense(split)
    results["routing"] = ex.run_routing(split, pred_cat, pred_pri)
    results["cross_validation"] = ex.run_cross_validation(split)
    results["priority_baselines"] = ex.run_priority_baselines(split)
    ex.save_results(results, out / "metrics.json")

    b = results["baselines"]
    plots.results_summary(
        ["NB", "SVM", "RF", "LSTM", "BiLSTM", "Dual BiLSTM", "ComplainSense"],
        [b["Naive Bayes"]["train_acc"], b["SVM"]["train_acc"], b["Random Forest"]["train_acc"],
         results["lstm"]["train_acc"], results["bilstm"]["train_acc"],
         results["dual_bilstm"]["train_cat_acc"], results["complainsense"]["train_cat_acc"]],
        [b["Naive Bayes"]["acc"], b["SVM"]["acc"], b["Random Forest"]["acc"],
         results["lstm"]["acc"], results["bilstm"]["acc"],
         results["dual_bilstm"]["cat"]["acc"], results["complainsense"]["cat"]["acc"]],
        results["routing"], out / "figures" / "results_summary.png")
    print(f"Saved metrics and figures to {out.resolve()}")


if __name__ == "__main__":
    main()
