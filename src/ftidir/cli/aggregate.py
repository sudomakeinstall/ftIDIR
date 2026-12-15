# System
import argparse
import csv
import json
import pathlib as pl

# Third Party
import matplotlib.figure
import matplotlib.ticker
import numpy as np
import torch as t

# Internal
from ftidir import config, model
from ftidir.cli import study as study_cli


def log_volume_error(metrics: dict, direction: str) -> float:
    """Mean over structures of |log(median det J / true ratio)|, the ratio
    (V_source / V_target) inverted for source_to_target; structures without a
    ratio or determinant are skipped."""
    medians = metrics[f"jacobian_median_{direction}"]
    inverted = direction == "source_to_target"
    errors = [
        abs(np.log(medians[name] * (ratio if inverted else 1 / ratio)))
        for name, ratio in metrics["volume_ratio_true"].items()
        if ratio and medians.get(name) and medians[name] > 0
    ]
    return float(np.mean(errors)) if errors else float("nan")


def pair_rows(
    subject: str, method: str, source: int, target: int, metrics: dict
) -> list[dict]:
    """One row per direction of a pair run's label metrics."""
    rows = []
    for direction in ["target_to_source", "source_to_target"]:
        dice = metrics[f"dice_{direction}"]
        rows.append(
            {
                "subject": subject,
                "method": method,
                "source": source,
                "target": target,
                "direction": direction,
                "dice_initial": metrics["dice_initial"]["mean"],
                "dice": dice["mean"],
                "log_volume_error": log_volume_error(metrics, direction),
                "folded_fraction": metrics.get("folded_fraction", {}).get(direction),
                "hd95": metrics.get(f"hd95_{direction}", {}).get("mean"),
                "assd": metrics.get(f"assd_{direction}", {}).get("mean"),
                **{f"dice_{name}": v for name, v in dice.items() if name != "mean"},
                **{
                    f"hd95_{name}": v
                    for name, v in metrics.get(f"hd95_{direction}", {}).items()
                    if name != "mean"
                },
            }
        )
    return rows


def read_json(path: pl.Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def collect(study: config.StudyConfig) -> tuple[list[dict], list[dict]]:
    """Per-pair rows and per subject and method summaries of finished runs."""
    rows, summaries = [], []
    for subject, method in study.selected(None, None):
        img = study.subject_io(subject, method, []).img
        method_dir = study.out_dir.expanduser() / subject.name / method.name
        method_rows, seconds = [], []
        pairs = study_cli.eval_pairs(subject, img)
        for source, target in pairs:
            pair_dir = method_dir / f"pair_{source}_{target}"
            metrics = read_json(pair_dir / "metrics.json")
            if metrics is None or "dice_target_to_source" not in metrics:
                continue
            metrics |= read_json(pair_dir / "surface.json") or {}
            method_rows += pair_rows(subject.name, method.name, source, target, metrics)
            seconds.append(metrics.get("train_seconds"))
        if not method_rows:
            continue
        sequence_metrics = read_json(method_dir / "metrics.json")
        if sequence_metrics is not None:
            seconds = [sequence_metrics.get("train_seconds")]
        rows += method_rows
        summaries.append(
            summarize(subject.name, method.name, method_rows, seconds)
            | consistency_summary(read_json(method_dir / "consistency.json"))
            | similarity_summary(read_json(method_dir / "similarity.json"))
            | storage(network_files(method.kind, method_dir, pairs))
        )
    return rows, summaries


def network_files(
    kind: str, method_dir: pl.Path, pairs: list[tuple[int, int]]
) -> list[pl.Path]:
    """Saved weights of a method; pairwise runs outside pairs (e.g. trained
    for tracking) are left out."""
    if kind == "sequence":
        return [f for f in [method_dir / model.SEQUENCE_NETWORK] if f.exists()]
    return sorted(
        method_dir / f"pair_{source}_{target}" / model.pair_network_name(direction)
        for source, target in pairs
        for direction in ["target_to_source", "source_to_target"]
        if (
            method_dir / f"pair_{source}_{target}" / model.pair_network_name(direction)
        ).exists()
    )


def storage(files: list[pl.Path]) -> dict:
    """Network count, parameter count and size on disk of saved weights."""
    parameters = sum(
        value.numel() for f in files for value in t.load(f, map_location="cpu").values()
    )
    return {
        "networks": len(files),
        "parameters": parameters,
        "weights_mb": sum(f.stat().st_size for f in files) / 1e6,
    }


def consistency_summary(results: dict | None) -> dict:
    """Mean over pairs and paths of each consistency error statistic."""
    summary = {}
    for kind in ["inverse", "transitivity"]:
        for stat in ["mean_mm", "p95_mm"]:
            values = [entry[stat] for entry in (results or {}).get(kind, [])]
            summary[f"{kind}_{stat}"] = float(np.mean(values)) if values else None
    return summary


def similarity_summary(results: list[dict] | None) -> dict:
    """Mean NCC after and before registration over both directions of the
    evaluated pairs."""
    return {
        key: float(np.mean([entry[key] for entry in results])) if results else None
        for key in ["ncc", "ncc_initial"]
    }


def summarize(
    subject: str,
    method: str,
    rows: list[dict],
    seconds: list,
) -> dict:
    def mean(key):
        values = [r[key] for r in rows if r[key] is not None]
        return float(np.nanmean(values)) if values else None

    return {
        "subject": subject,
        "method": method,
        "pairs": len(rows) // 2,
        "dice_initial": mean("dice_initial"),
        "dice": mean("dice"),
        "dice_min": min(r["dice"] for r in rows),
        "log_volume_error": mean("log_volume_error"),
        "folded_fraction": mean("folded_fraction"),
        "hd95": mean("hd95"),
        "assd": mean("assd"),
        "train_seconds": None if None in seconds else float(sum(seconds)),
    }


def write_csv(rows: list[dict], path: pl.Path):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def reference_curve(
    rows: list[dict], method: str, reference: int, key: str
) -> tuple[list[int], list[float]]:
    """Mean of key over both directions of each pair containing the reference
    frame, against the pair's other frame."""
    points = {}
    for r in rows:
        if r["method"] == method and reference in (r["source"], r["target"]):
            other = r["target"] if r["source"] == reference else r["source"]
            points.setdefault(other, []).append(r[key])
    frames = sorted(points)
    return frames, [float(np.mean(points[f])) for f in frames]


def plot_dice_vs_frame(rows: list[dict], subject: config.StudySubject, path: pl.Path):
    """Mean Dice of both directions against the other frame of each pair, one
    panel per reference frame and one line per method."""
    rows = [r for r in rows if r["subject"] == subject.name]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    references = subject.reference_frames
    fig = matplotlib.figure.Figure(figsize=(5 * len(references), 4))
    axes = fig.subplots(1, len(references), squeeze=False)[0]
    for ax, reference in zip(axes, references, strict=True):
        frames, initial = reference_curve(rows, methods[0], reference, "dice_initial")
        ax.plot(frames, initial, "--", color="0.5", label="initial")
        for method in methods:
            ax.plot(
                *reference_curve(rows, method, reference, "dice"),
                marker="o",
                markersize=3,
                label=method,
            )
        ax.set_title(f"{subject.name}: frame {reference} vs other frames")
        ax.set_xlabel("frame")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_ylabel("mean Dice")
        ax.grid(alpha=0.3)
    axes[-1].legend(fontsize="small")
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def aggregate(study: config.StudyConfig) -> pl.Path:
    out_dir = study.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, summaries = collect(study)
    if not rows:
        raise ValueError(f"no finished pair runs with label metrics in {out_dir}")
    write_csv(rows, out_dir / "results_pairs.csv")
    write_csv(summaries, out_dir / "results_summary.csv")
    for subject in study.subjects:
        if any(r["subject"] == subject.name for r in rows):
            plot_dice_vs_frame(rows, subject, out_dir / f"dice_{subject.name}.png")
    return out_dir


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="ftidir-aggregate",
        description="Collect the label metrics of a study into "
        "results_pairs.csv, results_summary.csv and Dice-vs-frame plots.",
    )
    parser.add_argument("manifest", type=pl.Path, help="study TOML file")
    args = parser.parse_args(argv)
    out_dir = aggregate(config.load_study(args.manifest))
    print((out_dir / "results_summary.csv").read_text())


if __name__ == "__main__":
    main()
