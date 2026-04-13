from __future__ import annotations

import json
import math
from pathlib import Path


DEFAULT_SIMULATION = {
    "update_launch_cycles": 24.0,
    "render_launch_cycles": 32.0,
    "warmstart_launch_cycles": 256.0,
    "reload_launch_cycles": 128.0,
    "stage_barrier_cycles": 192.0,
    "frame_barrier_cycles": 256.0,
    "densify_launch_cycles": 96.0,
    "densify_state_growth_per_event": 0.0005,
    "densify_delta_growth_coupling": 0.65,
    "max_state_growth_scale": 1.8,
    "active_state_bytes_per_pixel": 1.5,
}

DEFAULT_HARDWARE = {
    "baseline_bytes_per_cycle": 96.0,
    "baseline_tiles_per_cycle": 2.0,
    "baseline_pixels_per_cycle": 128.0,
    "baseline_update_math_bytes_per_cycle": 32.0,
    "dram_energy_pj_per_byte": 15.0,
    "tile_scheduler_energy_pj_per_tile": 2.0,
    "pixel_compute_energy_pj_per_pixel": 0.08,
    "update_launch_energy_pj": 1200.0,
    "render_launch_energy_pj": 2400.0,
    "stage_barrier_energy_pj": 16000.0,
    "frame_barrier_energy_pj": 32000.0,
    "densify_event_energy_pj": 20000.0,
}


def load_config(path: Path) -> dict:
    return json.loads(path.read_text())


def _clamp_ratio(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def _merge_section(config: dict, key: str, defaults: dict) -> dict:
    merged = defaults.copy()
    merged.update(config.get(key, {}))
    return merged


def _average_frame(frames: list[dict], key: str) -> float:
    return sum(float(frame[key]) for frame in frames) / max(len(frames), 1)


def _expand_training_frames(trace: dict) -> list[dict]:
    frames = list(trace.get("frames") or [])
    if not frames:
        raise ValueError("Trace does not contain any frame summaries.")

    schedule = trace.get("temporal_schedule") or {}
    configured_training_frame_count = int(
        schedule.get("configured_training_frame_count", len(frames))
    )
    configured_training_frame_count = max(configured_training_frame_count, 1)

    if configured_training_frame_count <= len(frames):
        return frames[:configured_training_frame_count]

    expanded = []
    for index in range(configured_training_frame_count):
        expanded.append(frames[index % len(frames)])
    return expanded


def _calls_for_iteration(total_calls: int, total_iterations: int, iteration_index: int) -> int:
    if total_iterations <= 0:
        return 0
    base = total_calls // total_iterations
    remainder = total_calls % total_iterations
    return base + (1 if iteration_index < remainder else 0)


def _visibility_limited_state_bytes(
    state_bytes: float,
    pixels_per_camera: float,
    simulation: dict,
) -> float:
    bytes_per_pixel_cap = float(simulation["active_state_bytes_per_pixel"])
    return min(state_bytes, pixels_per_camera * bytes_per_pixel_cap)


def evaluate_variant(trace: dict, variant: dict, hardware_config: dict, simulation_config: dict) -> dict:
    hardware = _merge_section({"hardware": hardware_config}, "hardware", DEFAULT_HARDWARE)
    simulation = _merge_section({"simulation": simulation_config}, "simulation", DEFAULT_SIMULATION)
    frames = _expand_training_frames(trace)
    schedule = trace.get("temporal_schedule") or {}
    gaussian_state = trace.get("gaussian_state") or {}
    cfg_summary = trace.get("cfg_summary") or {}

    state_bytes_baseline = float(
        _average_frame(frames, "upper_bound_state_bytes_per_render")
        or gaussian_state.get("full_state_bytes_per_gaussian", 0.0)
        * gaussian_state.get("initial_gaussians", 0.0)
    )
    delta_bytes_baseline = float(
        _average_frame(frames, "upper_bound_delta_bytes_per_update")
        or gaussian_state.get("temporal_delta_bytes_per_gaussian", 0.0)
        * gaussian_state.get("initial_gaussians", 0.0)
    )
    pixels_per_camera_mean = float(_average_frame(frames, "pixels_per_camera"))
    tiles_per_camera_mean = float(_average_frame(frames, "tiles_per_camera"))
    camera_count_mean = float(_average_frame(frames, "camera_count"))

    bytes_per_cycle = float(hardware["baseline_bytes_per_cycle"]) * float(
        variant.get("memory_bandwidth_scale", 1.0)
    )
    tiles_per_cycle = float(hardware["baseline_tiles_per_cycle"]) * float(
        variant.get("render_parallel_speedup", 1.0)
    )
    pixels_per_cycle = float(hardware["baseline_pixels_per_cycle"]) * float(
        variant.get("render_parallel_speedup", 1.0)
    )
    update_math_bytes_per_cycle = float(hardware["baseline_update_math_bytes_per_cycle"]) * float(
        1.0 + 0.5 * variant.get("update_fusion_overlap", 0.0)
    )

    state_compression = float(variant.get("state_compression", 1.0))
    delta_compression = float(variant.get("temporal_delta_compression", 1.0))
    contribution_filter = float(variant.get("contribution_filter_ratio", 1.0))
    reuse_ratio = float(variant.get("reuse_ratio", 1.0))
    fusion_overlap = _clamp_ratio(float(variant.get("update_fusion_overlap", 0.0)))

    stage1_iterations = int(schedule.get("stage1_iterations_per_frame", 0))
    stage2_iterations = int(schedule.get("stage2_iterations_per_frame", 0))
    stage1_render_calls = int(schedule.get("stage1_render_calls_per_frame", 0))
    stage2_render_calls = int(schedule.get("stage2_render_calls_per_frame", 0))
    densification_interval = int(cfg_summary.get("densification_interval", 0))

    memory_ready_cycle = 0.0
    render_ready_cycle = 0.0
    update_ready_cycle = 0.0
    dependency_ready_cycle = 0.0

    state_growth_scale = 1.0
    densify_events_total = 0
    overlap_saved_cycles = 0.0
    queue_wait_cycles = 0.0

    memory_service_cycles = 0.0
    render_service_cycles = 0.0
    update_service_cycles = 0.0
    control_cycles = 0.0
    update_bytes_total = 0.0
    render_bytes_total = 0.0
    state_transfer_bytes_total = 0.0
    tile_visits_total = 0.0
    pixels_processed_total = 0.0
    total_energy = 0.0
    frame_event_count = 0
    render_event_count = 0
    update_event_count = 0

    update_launch_cycles = float(simulation["update_launch_cycles"])
    render_launch_cycles = float(simulation["render_launch_cycles"])
    warmstart_launch_cycles = float(simulation["warmstart_launch_cycles"])
    reload_launch_cycles = float(simulation["reload_launch_cycles"])
    stage_barrier_cycles = float(simulation["stage_barrier_cycles"])
    frame_barrier_cycles = float(simulation["frame_barrier_cycles"])
    densify_launch_cycles = float(simulation["densify_launch_cycles"])
    densify_growth_rate = float(simulation["densify_state_growth_per_event"])
    densify_delta_growth_coupling = float(simulation["densify_delta_growth_coupling"])
    max_state_growth_scale = float(simulation["max_state_growth_scale"])

    def schedule_memory_event(
        dependency_cycle: float,
        bytes_amount: float,
        launch_cycles: float,
        launch_energy: float,
    ) -> float:
        nonlocal memory_ready_cycle
        nonlocal queue_wait_cycles
        nonlocal memory_service_cycles
        nonlocal control_cycles
        nonlocal total_energy
        nonlocal state_transfer_bytes_total

        start_cycle = max(dependency_cycle, memory_ready_cycle)
        queue_wait_cycles += max(0.0, start_cycle - dependency_cycle)
        memory_cycles = bytes_amount / max(bytes_per_cycle, 1e-9)
        finish_cycle = start_cycle + launch_cycles + memory_cycles
        memory_ready_cycle = finish_cycle
        memory_service_cycles += memory_cycles
        control_cycles += launch_cycles
        state_transfer_bytes_total += bytes_amount
        total_energy += bytes_amount * float(hardware["dram_energy_pj_per_byte"]) + launch_energy
        return finish_cycle

    def schedule_render_event(
        dependency_cycle: float,
        frame: dict,
        current_state_scale: float,
    ) -> float:
        nonlocal memory_ready_cycle
        nonlocal render_ready_cycle
        nonlocal queue_wait_cycles
        nonlocal memory_service_cycles
        nonlocal render_service_cycles
        nonlocal control_cycles
        nonlocal render_bytes_total
        nonlocal tile_visits_total
        nonlocal pixels_processed_total
        nonlocal total_energy
        nonlocal render_event_count

        raw_state_bytes = float(frame["upper_bound_state_bytes_per_render"]) * current_state_scale
        working_set_bytes = _visibility_limited_state_bytes(
            raw_state_bytes, float(frame["pixels_per_camera"]), simulation
        )
        render_bytes = working_set_bytes * state_compression * contribution_filter * reuse_ratio
        tile_visits = float(frame["tiles_per_camera"]) * contribution_filter
        pixels_processed = float(frame["pixels_per_camera"]) * contribution_filter * reuse_ratio

        start_cycle = max(dependency_cycle, memory_ready_cycle, render_ready_cycle)
        queue_wait_cycles += max(0.0, start_cycle - dependency_cycle)

        memory_cycles = render_bytes / max(bytes_per_cycle, 1e-9)
        tile_cycles = tile_visits / max(tiles_per_cycle, 1e-9)
        pixel_cycles = pixels_processed / max(pixels_per_cycle, 1e-9)
        render_cycles = max(tile_cycles, pixel_cycles)

        memory_finish = start_cycle + render_launch_cycles + memory_cycles
        render_finish = start_cycle + render_launch_cycles + render_cycles
        finish_cycle = max(memory_finish, render_finish)

        memory_ready_cycle = memory_finish
        render_ready_cycle = render_finish
        memory_service_cycles += memory_cycles
        render_service_cycles += render_cycles
        control_cycles += render_launch_cycles
        render_bytes_total += render_bytes
        tile_visits_total += tile_visits
        pixels_processed_total += pixels_processed
        total_energy += (
            render_bytes * float(hardware["dram_energy_pj_per_byte"])
            + tile_visits * float(hardware["tile_scheduler_energy_pj_per_tile"])
            + pixels_processed * float(hardware["pixel_compute_energy_pj_per_pixel"])
            + float(hardware["render_launch_energy_pj"])
        )
        render_event_count += 1
        return finish_cycle

    def schedule_update_event(
        dependency_cycle: float,
        frame: dict,
        current_state_scale: float,
    ) -> tuple[float, float]:
        nonlocal memory_ready_cycle
        nonlocal update_ready_cycle
        nonlocal queue_wait_cycles
        nonlocal memory_service_cycles
        nonlocal update_service_cycles
        nonlocal control_cycles
        nonlocal update_bytes_total
        nonlocal total_energy
        nonlocal update_event_count
        nonlocal overlap_saved_cycles

        delta_scale = 1.0 + (current_state_scale - 1.0) * densify_delta_growth_coupling
        update_bytes = (
            float(frame["upper_bound_delta_bytes_per_update"])
            * delta_scale
            * delta_compression
        )

        start_cycle = max(dependency_cycle, memory_ready_cycle, update_ready_cycle)
        queue_wait_cycles += max(0.0, start_cycle - dependency_cycle)

        memory_cycles = update_bytes / max(bytes_per_cycle, 1e-9)
        update_cycles = update_bytes / max(update_math_bytes_per_cycle, 1e-9)
        body_cycles = max(memory_cycles, update_cycles)
        finish_cycle = start_cycle + update_launch_cycles + body_cycles

        memory_ready_cycle = start_cycle + update_launch_cycles + memory_cycles
        update_ready_cycle = start_cycle + update_launch_cycles + update_cycles
        memory_service_cycles += memory_cycles
        update_service_cycles += update_cycles
        control_cycles += update_launch_cycles
        update_bytes_total += update_bytes
        total_energy += (
            update_bytes * float(hardware["dram_energy_pj_per_byte"])
            + float(hardware["update_launch_energy_pj"])
        )
        update_event_count += 1

        visible_cycle = start_cycle + update_launch_cycles + body_cycles * (1.0 - fusion_overlap)
        overlap_saved_cycles += max(0.0, finish_cycle - visible_cycle)
        return finish_cycle, visible_cycle

    if frames:
        first_state_bytes = state_bytes_baseline * state_compression
        dependency_ready_cycle = schedule_memory_event(
            dependency_ready_cycle,
            first_state_bytes,
            warmstart_launch_cycles + frame_barrier_cycles,
            float(hardware["frame_barrier_energy_pj"]),
        )
        frame_event_count += 1

    for frame_index, frame in enumerate(frames):
        frame_dependency = dependency_ready_cycle

        for iteration_index in range(stage1_iterations):
            render_calls = _calls_for_iteration(stage1_render_calls, stage1_iterations, iteration_index)
            iteration_dependency = frame_dependency
            for _ in range(render_calls):
                iteration_dependency = schedule_render_event(
                    iteration_dependency, frame, state_growth_scale
                )
            update_finish, visible_cycle = schedule_update_event(
                iteration_dependency, frame, state_growth_scale
            )
            frame_dependency = max(update_finish, visible_cycle)

        if stage2_iterations > 0:
            stage_bytes = state_bytes_baseline * state_growth_scale * state_compression
            frame_dependency = schedule_memory_event(
                frame_dependency,
                stage_bytes,
                stage_barrier_cycles,
                float(hardware["stage_barrier_energy_pj"]),
            )

        for iteration_index in range(stage2_iterations):
            render_calls = _calls_for_iteration(stage2_render_calls, stage2_iterations, iteration_index)
            iteration_dependency = frame_dependency
            for _ in range(render_calls):
                iteration_dependency = schedule_render_event(
                    iteration_dependency, frame, state_growth_scale
                )
            update_finish, visible_cycle = schedule_update_event(
                iteration_dependency, frame, state_growth_scale
            )
            frame_dependency = max(update_finish, visible_cycle)

            if densification_interval > 0 and (iteration_index + 1) % densification_interval == 0:
                densify_events_total += 1
                update_ready_cycle = max(update_ready_cycle, frame_dependency) + densify_launch_cycles
                control_cycles += densify_launch_cycles
                total_energy += float(hardware["densify_event_energy_pj"])
                state_growth_scale = min(
                    max_state_growth_scale, state_growth_scale * (1.0 + densify_growth_rate)
                )
                frame_dependency = max(frame_dependency, update_ready_cycle)

        dependency_ready_cycle = frame_dependency
        if frame_index < len(frames) - 1:
            reload_bytes = state_bytes_baseline * state_growth_scale * state_compression
            dependency_ready_cycle = schedule_memory_event(
                dependency_ready_cycle,
                reload_bytes,
                reload_launch_cycles + frame_barrier_cycles,
                float(hardware["frame_barrier_energy_pj"]),
            )
            frame_event_count += 1

    total_cycles = max(
        dependency_ready_cycle,
        memory_ready_cycle,
        render_ready_cycle,
        update_ready_cycle,
    )

    # These component totals are reported as service surfaces rather than wall-clock decomposition.
    update_cycles_total = update_service_cycles + control_cycles * 0.5
    render_cycles_total = render_service_cycles + control_cycles * 0.5

    return {
        "variant": variant["name"],
        "innovation_focus": variant.get("innovation_focus", ""),
        "trace_mode": (trace.get("temporal_schedule") or {}).get("mode", "unknown"),
        "temporal_frame_count": float(len(frames)),
        "mean_camera_count": camera_count_mean,
        "mean_pixels_per_camera": pixels_per_camera_mean,
        "mean_tiles_per_camera": tiles_per_camera_mean,
        "render_event_count": float(render_event_count),
        "update_event_count": float(update_event_count),
        "densify_events_total": float(densify_events_total),
        "state_growth_scale_final": state_growth_scale,
        "update_bytes": update_bytes_total,
        "render_state_bytes": render_bytes_total,
        "state_transfer_bytes": state_transfer_bytes_total,
        "tile_visits": tile_visits_total,
        "pixels_processed": pixels_processed_total,
        "memory_cycles": memory_service_cycles,
        "update_cycles": update_cycles_total,
        "render_cycles": render_cycles_total,
        "control_cycles": control_cycles,
        "queue_wait_cycles": queue_wait_cycles,
        "overlap_saved_cycles": overlap_saved_cycles,
        "total_cycles": total_cycles,
        "total_energy_pj": total_energy,
    }


def evaluate_trace(trace: dict, config: dict) -> list[dict]:
    hardware = config.get("hardware", {})
    simulation = config.get("simulation", {})
    results = [
        evaluate_variant(trace, variant, hardware, simulation) for variant in config["variants"]
    ]

    baseline = next(result for result in results if result["variant"] == "baseline")
    for result in results:
        result["speedup_vs_baseline"] = baseline["total_cycles"] / max(result["total_cycles"], 1e-9)
        result["energy_reduction_vs_baseline"] = baseline["total_energy_pj"] / max(
            result["total_energy_pj"], 1e-9
        )
    return results


def aggregate_results(per_trace_results: list[list[dict]]) -> list[dict]:
    buckets: dict[str, list[dict]] = {}
    for trace_results in per_trace_results:
        for result in trace_results:
            buckets.setdefault(result["variant"], []).append(result)

    aggregated = []
    for variant, results in buckets.items():
        summary = {
            "variant": variant,
            "innovation_focus": results[0]["innovation_focus"],
            "trace_count": len(results),
        }
        numeric_keys = [
            key
            for key, value in results[0].items()
            if isinstance(value, (int, float))
        ]
        for key in numeric_keys:
            summary[key] = sum(float(result[key]) for result in results) / len(results)
        aggregated.append(summary)
    return sorted(aggregated, key=lambda item: item["total_cycles"])


def markdown_table(results: list[dict]) -> str:
    lines = [
        "| Variant | Focus | Speedup vs baseline | Energy reduction | Total cycles | Queue wait |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            (
                "| {variant} | {focus} | {speedup:.2f}x | {energy:.2f}x | "
                "{cycles:.2f} | {queue_wait:.2f} |"
            ).format(
                variant=result["variant"],
                focus=result["innovation_focus"] or "-",
                speedup=result["speedup_vs_baseline"],
                energy=result["energy_reduction_vs_baseline"],
                cycles=result["total_cycles"],
                queue_wait=result["queue_wait_cycles"],
            )
        )
    return "\n".join(lines)
