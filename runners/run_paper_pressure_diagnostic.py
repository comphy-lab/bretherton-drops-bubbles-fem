"""Inspect a saved pressure-gate failure without solving or advancing it.

The native area-weighted pressure RMS is compared with an independent integral
over straight P1 pressure traces. Diagnostic success does not qualify the saved
state for continuation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from problems import paper_bubble as model
from runners import run_paper_case as runner


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integrate_lower(fields, native_area):
    """Integrate a straight radial P1 pressure trace with three-point Gauss."""
    radius, axial, pressure = (fields[name] for name in ("coordinate_x", "coordinate_y", "pressure"))
    require(len(radius) > 1 and len(radius) == len(axial) == len(pressure), "invalid field lengths")
    require(all(math.isfinite(float(x)) for values in (radius, axial, pressure) for x in values),
            "nonfinite boundary field")
    require(min(radius) >= -1e-12 and max(axial) - min(axial) <= 1e-10,
            "lower port must be radial and planar")
    require(math.isfinite(native_area) and native_area > 0, "invalid native area")
    connectivity, kinds = fields["connectivity"], fields["element_types"]
    require(len(connectivity) == len(kinds) and len(connectivity) > 0, "invalid edge inventory")
    totals = [0.0, 0.0, 0.0, 0.0]
    adjacency, edges, contributions = {}, set(), []
    for row, kind in zip(connectivity, kinds, strict=True):
        require(kind in (1, 2), "unsupported native line type")
        count = 2 if kind == 1 else 3
        require(len(row) >= count, "short edge connectivity")
        indices = row[:count]
        require(all(isinstance(i, int) and 0 <= i < len(radius) for i in indices), "invalid node index")
        first, last = indices[0], indices[-1]
        edge = tuple(sorted((first, last)))
        require(first != last and edge not in edges, "duplicate or degenerate edge")
        edges.add(edge)
        adjacency.setdefault(first, []).append(last)
        adjacency.setdefault(last, []).append(first)
        length = math.hypot(radius[last] - radius[first], axial[last] - axial[first])
        require(length > 0, "zero length edge")
        if count == 3:
            middle = indices[1]
            require(abs(radius[middle] - (radius[first] + radius[last]) / 2) <= 1e-10
                    and abs(axial[middle] - (axial[first] + axial[last]) / 2) <= 1e-10,
                    "curved or nonuniform quadratic edge")
            require(abs(pressure[middle] - (pressure[first] + pressure[last]) / 2)
                    <= 1e-10 * max(1.0, abs(pressure[first]), abs(pressure[last])),
                    "pressure trace is not P1")
        energy = 0.0
        for position, weight in ((0.5 - math.sqrt(3 / 5) / 2, 5 / 18),
                                 (0.5, 4 / 9), (0.5 + math.sqrt(3 / 5) / 2, 5 / 18)):
            r = radius[first] * (1 - position) + radius[last] * position
            p = pressure[first] * (1 - position) + pressure[last] * position
            measure = 2 * math.pi * r * length * weight
            totals[0] += measure
            totals[1] += measure * p
            totals[2] += measure * p * p
            energy += measure * p * p
        totals[3] += length
        contributions.append({"r_min": min(radius[first], radius[last]),
                              "r_max": max(radius[first], radius[last]),
                              "pressure_squared_integral": energy})
    endpoints = [node for node, neighbours in adjacency.items() if len(neighbours) == 1]
    require(len(endpoints) == 2 and all(len(neighbours) in (1, 2) for neighbours in adjacency.values()),
            "port must be a simple chain")
    reached, pending = set(), [endpoints[0]]
    while pending:
        node = pending.pop()
        if node not in reached:
            reached.add(node)
            pending.extend(adjacency[node])
    require(reached == set(adjacency), "disconnected port")
    require(math.isclose(totals[3], max(radius) - min(radius), rel_tol=1e-10, abs_tol=1e-12),
            "overlapping or nonradial edges")
    require(math.isclose(totals[0], native_area, rel_tol=1e-9, abs_tol=1e-12),
            "independent area differs from native measure")
    return {"area": totals[0], "pressure_mean": totals[1] / totals[0],
            "pressure_rms": math.sqrt(totals[2] / totals[0]),
            "max_abs_pressure": max(abs(p) for p in pressure),
            "edge_pressure_squared_integrals": sorted(contributions, key=lambda x: x["r_min"]),
            "method": "straight radial edges; P1 pressure; three-point Gauss; 2*pi*r once"}


def validate_failed_summary(summary, restart):
    """Require an explicit pressure failure at the exact sampled checkpoint."""
    require(isinstance(summary, dict), "parent summary must be an object")
    checks = summary.get("checks")
    phase = summary.get("stationary_phase")
    require(isinstance(checks, dict) and isinstance(phase, dict), "invalid parent checks or phase")
    checkpoint = phase.get("verified_checkpoint")
    require(isinstance(checkpoint, dict), "invalid parent checkpoint")
    stage = restart["stage"]
    require(summary.get("scientific_status") == "checks_failed"
            and summary.get("completion_reached") is False
            and summary.get("phase_completion_reached") is False,
            "diagnostic requires an explicitly unqualified phase")
    require(set(checks) == {"stationary", "lower_static_pressure", "flux", "volume", "volume_integrals"}
            and checks["lower_static_pressure"] is False
            and all(value is True for key, value in checks.items() if key != "lower_static_pressure"),
            "diagnostic requires pressure failure with the other four checks passing")
    require(stage["kind"] == "completed_polish" and summary.get("bond") == stage["bond"]
            and checkpoint.get("bond_index") == stage["bond_index"]
            and checkpoint.get("bond") == stage["bond"], "summary differs from sampled stage")
    for name in ("lower_pressure_rms", "stationary_residual_linf"):
        value = summary.get(name)
        require(isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value) and value >= 0, "invalid parent measure")


def preflight(options):
    case_path = options.case.expanduser().resolve(strict=True)
    raw_case = case_path.read_bytes()
    case = model.read_case(case_path)
    require(case_path.read_bytes() == raw_case, "case changed during validation")
    case_hash = hashlib.sha256(raw_case).hexdigest()
    component = runner.component_revision()
    runner.require_clean_source(component)
    environment = runner.pyoomph_revision()
    runner.require_pinned_environment(environment)
    script = Path(__file__).resolve()
    require(runner._git(ROOT, "show", f"HEAD:{script.relative_to(ROOT).as_posix()}")
            == script.read_bytes(), "diagnostic runner is not its committed source")
    restart = runner.validate_restart(options.restart_from, case, case_hash,
        component=component, environment=environment, azimuthal_stability=False)
    parent_runtime = Path(restart["parent_manifest"]["path"]).parent
    summary_path = parent_runtime / "summary.json"
    require(summary_path.is_file() and not summary_path.is_symlink(), "missing regular parent summary")
    raw_summary = summary_path.read_bytes()

    def reject_constant(value):
        raise ValueError("nonfinite JSON value: " + value)

    summary = json.loads(raw_summary, parse_constant=reject_constant)
    validate_failed_summary(summary, restart)
    relative = summary["stationary_phase"]["verified_checkpoint"].get("resume_packet")
    require(isinstance(relative, str) and (parent_runtime / relative).resolve()
            == Path(restart["packet"]["path"]), "summary points to another checkpoint")
    require(summary["lower_pressure_rms"] > case["tolerances"]["pressure_boundary_absolute"],
            "parent pressure measure does not fail the unchanged case gate")
    records = [restart["packet"], restart["parent_manifest"], restart["state"], *restart["meshes"],
               {"path": str(summary_path), "sha256": hashlib.sha256(raw_summary).hexdigest()},
               {"path": str(case_path), "sha256": case_hash}]
    verify_inputs(records)
    return case, component, environment, restart, summary, records


def verify_inputs(records):
    for record in records:
        require(runner.sha256_file(Path(record["path"])) == record["sha256"], "parent input changed")


def extract_lower(problem):
    cache = problem.get_cached_mesh_data("liquid/lower", nondimensional=True, tesselate_tri=False,
        eigenvector=None, history_index=0, discontinuous=False)
    require(cache is not None and not cache.mesh.is_mesh_distributed(), "serial lower mesh required")
    fields = {}
    for name in ("coordinate_x", "coordinate_y", "pressure", "velocity_x", "velocity_y"):
        require(name in cache.nodal_field_inds, "missing native boundary field: " + name)
        fields[name] = [float(value) for value in cache.get_data(name)]
    fields["connectivity"] = [[int(value) for value in row] for row in cache.elem_indices]
    fields["element_types"] = [int(value) for value in cache.elem_types]
    return fields


def inspect_state(case, restart, parent_summary, records, output):
    """Load, measure and compare state signatures; perform no nonlinear solve."""
    verify_inputs(records)
    with model.build_problem(case, initial_bond=restart["stage"]["bond"]) as problem:
        problem.set_output_directory(str(output / "solver"))
        problem.set_linear_solver("superlu")
        problem.set_c_compiler("system")
        problem.initialise()
        verify_inputs(records)
        model._load_stationary_restart(problem, case, output, restart, False)
        before = model._stationary_state_signature(problem, False)
        residual = model._stationary_residual(problem)
        area = problem.observable("area", "liquid/lower")
        require(math.isfinite(area) and area > 0, "nonpositive native area")
        squared = problem.observable("pressure_squared", "liquid/lower")
        require(math.isfinite(squared) and squared >= 0, "invalid native squared-pressure integral")
        native = {"area": area,
                  "pressure_mean": problem.observable("pressure", "liquid/lower") / area,
                  "pressure_rms": math.sqrt(squared / area)}
        fields = extract_lower(problem)
        independent = integrate_lower(fields, area)
        after = model._stationary_state_signature(problem, False)
        require(before == after, "sampling changed the native state signature")
        verify_inputs(records)
        require(math.isclose(native["pressure_rms"], independent["pressure_rms"],
                             rel_tol=1e-8, abs_tol=1e-13), "native and independent RMS disagree")
        require(math.isclose(native["pressure_rms"], parent_summary["lower_pressure_rms"],
                             rel_tol=1e-8, abs_tol=1e-13), "loaded RMS differs from parent failure")
        require(math.isclose(native["pressure_mean"], independent["pressure_mean"],
                             rel_tol=1e-8, abs_tol=1e-13), "native and independent means disagree")
        require(math.isfinite(residual) and residual >= 0, "invalid loaded stationary residual")
        runner._exclusive_json(output / "lower-fields.json", fields)
        result = {"diagnostic_only": True, "parent_scientific_status": "checks_failed",
                  "parent_remains_unqualified": True, "sampled_bond": restart["stage"]["bond"],
                  "case_target_bond": case["physics"]["bond"], "native": native,
                  "independent": independent, "stationary_residual_linf": residual,
                  "state_signature_before": before, "state_signature_after": after,
                  "parent_inputs_unchanged": True,
                  "operations": "load_state + stationary BC preparation hook + snapshot/restore + residual + observable/cache sampling",
                  "parent_stationary_residual_linf": parent_summary["stationary_residual_linf"],
                  "stationary_residual_difference": residual - parent_summary["stationary_residual_linf"],
                  "solve_remesh_time_eigen_operations": 0,
                  "limitations": "No discretisation convergence, causality, continuation or wholecase qualification."}
        runner._exclusive_json(output / "diagnostic-result.json", result)
    return result


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("case", type=Path)
    parser.add_argument("--restart-from", type=Path, required=True)
    parser.add_argument("--inspect-failed-pressure", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args(arguments)
    try:
        case, component, environment, restart, summary, records = preflight(options)
        output = runner.validate_output_path(options.out)
        if options.check:
            print(json.dumps({"status": "checked", "native_imported": False,
                              "diagnostic_only": True, "inputs": records}, allow_nan=False))
            return 0
        script = Path(__file__).resolve()
        case_record = records[-1]
        manifest = {"schema": "pyoomph-runner-manifest-v1", "created_at": runner.datetime.now(runner.UTC).isoformat(),
                    "case_file": case_record["path"], "diagnostic_case_path": case_record["path"],
                    "case_sha256": case_record["sha256"], "case_id": case["case_id"],
                    "case_fields_used": list(model.CASE_FIELDS_USED),
                    "nondimensionalization": case["nondimensionalization"],
                    "units": "nondimensional (sigma=mu_liquid=R0=1)",
                    "argv": [sys.executable, str(script), *arguments],
                    "runner": {"path": str(script), "sha256": runner.sha256_file(script)},
                    "runner_path": str(script), "runner_sha256": runner.sha256_file(script),
                    "component_commit": component["commit"], "component": component, "pyoomph": environment,
                    "azimuthal_stability": False, "diagnostic_only": True,
                    "parent_remains_unqualified": True, "restart": restart, "diagnostic_inputs": records}
        json.dumps(manifest, allow_nan=False)
        verify_inputs(records)
        output = runner.validate_output_path(output)
        if not output.exists():
            output.mkdir(parents=True, exist_ok=False)
        runner.create_run_manifest(output, manifest)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    try:
        runner.append_progress(output, {"event": "start", "case_id": case["case_id"],
                                       "diagnostic_only": True}, first=True)
        result = inspect_state(case, restart, summary, records, output)
        runner.append_progress(output, {"event": "diagnostic_completed", "diagnostic_only": True,
                                       "parent_remains_unqualified": True})
        print(json.dumps({"status": "diagnostic_completed", "native": result["native"],
                          "parent_remains_unqualified": True}, allow_nan=False))
        return 0
    except (Exception, KeyboardInterrupt, SystemExit) as exc:  # noqa: BLE001 - retain every terminal failure
        failure = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                   "diagnostic_only": True, "parent_remains_unqualified": True}
        try:
            runner.append_progress(output, {"event": "failure", **failure})
        except OSError as record_error:
            print(f"cannot record terminal progress: {record_error}", file=sys.stderr)
        try:
            runner._exclusive_json(output / "diagnostic-failure.json", failure)
        except OSError as record_error:
            print(f"cannot record diagnostic failure: {record_error}", file=sys.stderr)
        print(f"pressure diagnostic failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == "__main__":
    raise SystemExit(main())
