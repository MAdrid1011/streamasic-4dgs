from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

from streamasic_model import aggregate_results, evaluate_trace, load_config, markdown_table


QUALITY_DIRECTIONS = {
    "psnr": "maximize",
    "ssim": "maximize",
    "lpips": "minimize",
}


def load_trace(path: Path) -> dict:
    return json.loads(path.read_text())


def normalize_metric_name(metric: str) -> str:
    return "".join(ch for ch in metric.lower() if ch.isalnum())


def extract_metric_value(container: dict | None, metric: str) -> float | None:
    if not isinstance(container, dict):
        return None
    target = normalize_metric_name(metric)
    for key, value in container.items():
        if not isinstance(value, (int, float)):
            continue
        normalized_key = normalize_metric_name(str(key))
        if normalized_key == target or normalized_key.endswith(target):
            return float(value)
    return None


def compute_relative_loss(metric: str, reference: float, candidate: float) -> float:
    denominator = max(abs(reference), 1e-12)
    if QUALITY_DIRECTIONS[metric] == "minimize":
        delta = max(candidate - reference, 0.0)
    else:
        delta = max(reference - candidate, 0.0)
    return delta / denominator


def evaluate_scene_gate(trace: dict, config: dict) -> dict:
    scene_name = trace.get("scene_name") or "unknown"
    preparation = trace.get("scene_preparation") or {}
    require_trusted = bool(config.get("require_trusted_scene_identity", True))
    blocked_reasons: list[str] = []
    if not preparation:
        if require_trusted:
            blocked_reasons.append("missing preparation_metadata.json")
    elif require_trusted and not preparation.get("scene_identity_trusted", False):
        blocked_reasons.append(
            "scene identity is not trusted"
            f" (status={preparation.get('identity_status', 'unknown')})"
        )
    return {
        "scene_name": scene_name,
        "status": "passed" if not blocked_reasons else "blocked",
        "identity_status": preparation.get("identity_status"),
        "scene_identity_trusted": preparation.get("scene_identity_trusted"),
        "camera_metadata_source_root": preparation.get("camera_metadata_source_root"),
        "init_model_root": preparation.get("init_model_root"),
        "blocked_reasons": blocked_reasons,
    }


def evaluate_quality_gate(trace: dict, config: dict) -> dict:
    scene_name = trace.get("scene_name") or "unknown"
    required_metrics = [metric.lower() for metric in config.get("required_metrics", QUALITY_DIRECTIONS.keys())]
    max_relative_loss = float(config.get("max_relative_loss", 0.001))
    block_on_missing = bool(config.get("block_on_missing", True))
    block_on_violation = bool(config.get("block_on_violation", True))

    payload = trace.get("quality_metrics") or {}
    reference = payload.get("reference") or payload.get("baseline")
    candidate = payload.get("candidate") or payload.get("measured") or payload.get("current")
    relative_losses = payload.get("relative_losses") or payload.get("losses")

    metrics = []
    missing_metrics: list[str] = []
    violating_metrics: list[str] = []
    if not payload:
        missing_metrics = required_metrics[:]

    for metric in required_metrics:
        reference_value = extract_metric_value(reference, metric)
        candidate_value = extract_metric_value(candidate, metric)
        relative_loss = extract_metric_value(relative_losses, metric)
        if relative_loss is None and reference_value is not None and candidate_value is not None:
            relative_loss = compute_relative_loss(metric, reference_value, candidate_value)
        passed = relative_loss is not None and relative_loss <= max_relative_loss
        if relative_loss is None and metric not in missing_metrics:
            missing_metrics.append(metric)
        elif relative_loss is not None and relative_loss > max_relative_loss:
            violating_metrics.append(metric)
        metrics.append(
            {
                "metric": metric,
                "direction": QUALITY_DIRECTIONS[metric],
                "reference": reference_value,
                "candidate": candidate_value,
                "relative_loss": relative_loss,
                "threshold": max_relative_loss,
                "passed": passed,
            }
        )

    blocked_reasons: list[str] = []
    if missing_metrics and block_on_missing:
        blocked_reasons.append(
            "missing quality metrics: " + ", ".join(sorted(set(missing_metrics)))
        )
    if violating_metrics and block_on_violation:
        blocked_reasons.append(
            "quality loss exceeds threshold for: " + ", ".join(sorted(set(violating_metrics)))
        )

    return {
        "scene_name": scene_name,
        "status": "passed" if not blocked_reasons else "blocked",
        "max_relative_loss": max_relative_loss,
        "metrics": metrics,
        "blocked_reasons": blocked_reasons,
    }


def summarize_gate(trace_payload: list[dict], key: str) -> dict:
    blocked_reasons: list[str] = []
    status = "passed"
    max_relative_loss = None
    for trace_entry in trace_payload:
        gate = trace_entry[key]
        if gate.get("status") != "passed":
            status = "blocked"
            for reason in gate.get("blocked_reasons", []):
                blocked_reasons.append(f"{trace_entry['scene_name']}: {reason}")
        if max_relative_loss is None and "max_relative_loss" in gate:
            max_relative_loss = gate["max_relative_loss"]
    summary = {
        "status": status,
        "blocked_reasons": blocked_reasons,
    }
    if max_relative_loss is not None:
        summary["max_relative_loss"] = max_relative_loss
    return summary


def gate_markdown(title: str, summary: dict) -> list[str]:
    lines = [f"## {title}", "", f"Status: `{summary['status']}`"]
    if "max_relative_loss" in summary:
        lines.append(
            "Threshold: `{:.3f}%` max relative loss".format(summary["max_relative_loss"] * 100.0)
        )
    if summary["blocked_reasons"]:
        lines.extend(["", "Blocked reasons:"])
        lines.extend(f"- {reason}" for reason in summary["blocked_reasons"])
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate StreamASIC trace-based architecture variants.")
    parser.add_argument("--trace-glob", required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trace_paths = [Path(path) for path in sorted(glob.glob(args.trace_glob))]
    if not trace_paths:
        raise FileNotFoundError(f"No trace files matched {args.trace_glob}")

    config = load_config(args.config)
    scene_gate_config = config.get("scene_gate", {})
    quality_gate_config = config.get("quality_gate", {})
    per_trace_results = []
    trace_payload = []
    for trace_path in trace_paths:
        trace = load_trace(trace_path)
        results = evaluate_trace(trace, config)
        scene_gate = evaluate_scene_gate(trace, scene_gate_config)
        quality_gate = evaluate_quality_gate(trace, quality_gate_config)
        per_trace_results.append(results)
        trace_payload.append(
            {
                "trace_path": str(trace_path),
                "scene_name": trace.get("scene_name"),
                "manifest_entry": trace.get("manifest_entry"),
                "results": results,
                "scene_gate": scene_gate,
                "quality_gate": quality_gate,
            }
        )

    aggregate = aggregate_results(per_trace_results)
    best_variant = min(aggregate, key=lambda item: item["total_cycles"])
    scene_gate_summary = summarize_gate(trace_payload, "scene_gate")
    quality_gate_summary = summarize_gate(trace_payload, "quality_gate")
    blocked_reasons = scene_gate_summary["blocked_reasons"] + quality_gate_summary["blocked_reasons"]
    trace_modes = sorted(
        {str(result.get("trace_mode", "unknown")) for trace_results in per_trace_results for result in trace_results}
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "status": "ok" if not blocked_reasons else "blocked",
        "config_path": str(args.config),
        "simulator": {
            "model": "event_driven_stride_like",
            "trace_modes": trace_modes,
        },
        "trace_count": len(trace_paths),
        "traces": trace_payload,
        "aggregate_results": aggregate,
        "best_variant": best_variant,
        "scene_gate": scene_gate_summary,
        "quality_gate": quality_gate_summary,
        "blocked_reasons": blocked_reasons,
    }
    args.output.write_text(json.dumps(payload, indent=2))

    markdown_path = args.output.with_suffix(".md")
    markdown = [
        "# StreamASIC Trace Evaluation",
        "",
        f"Status: `{payload['status']}`",
        "Simulator: `event_driven_stride_like`",
        "Trace modes: {}".format(", ".join(trace_modes) if trace_modes else "unknown"),
        "",
        *gate_markdown("Scene Trust", scene_gate_summary),
        "",
        *gate_markdown("Quality Gate", quality_gate_summary),
        "",
        markdown_table(aggregate),
        "",
        "Best variant: `{}`".format(best_variant["variant"]),
        "Focus: {}".format(best_variant.get("innovation_focus", "-")),
        (
            "Best-variant decomposition: update `{:.2f}` cycles, render `{:.2f}` cycles, "
            "queue wait `{:.2f}` cycles, energy `{:.2f}` pJ."
        ).format(
            best_variant["update_cycles"],
            best_variant["render_cycles"],
            best_variant["queue_wait_cycles"],
            best_variant["total_energy_pj"],
        ),
    ]
    markdown_path.write_text("\n".join(markdown))

    print(f"Wrote evaluation JSON to {args.output}")
    print(f"Wrote evaluation markdown to {markdown_path}")
    print(json.dumps(best_variant, indent=2))


if __name__ == "__main__":
    main()
