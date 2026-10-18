"""Explicit, qualified stationary transition to a declared corner mesh variant.

All preflight functions are independent of pyoomph. A portable checkpoint is
not a numerical qualification: the canonical parent summary is bound separately.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from problems.paper_bubble import case_geometry, stationary_bond_schedule, validate_case

ORIGINAL_TEMPLATE = "PaperTwoPhaseMesh"
CORNER_TEMPLATE = "PaperCornerRefinedMesh"
LINEAGE_SCHEMA = "herrada-corner-transition-v1"
CHECK_NAMES = {"stationary", "lower_static_pressure", "flux", "volume", "volume_integrals"}


def validate_case_pair(original_case: dict, target_case: dict) -> None:
    """Permit exactly one declared numerical-template change."""
    validate_case(original_case)
    validate_case(target_case)
    if (original_case["physics"]["problem"] != "finite_gas_bubble"
            or original_case["mesh"]["template"] != ORIGINAL_TEMPLATE
            or target_case["mesh"]["template"] != CORNER_TEMPLATE):
        raise ValueError("corner transition requires the original and declared refined templates")
    expected = copy.deepcopy(original_case)
    expected["mesh"]["template"] = CORNER_TEMPLATE
    if expected != target_case:
        raise ValueError("corner transition may change only mesh.template")


def _finite(mapping: dict, name: str, *, nonnegative=False, positive=False) -> float:
    value = mapping.get(name)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (nonnegative and value < 0)
            or (positive and value <= 0)):
        raise ValueError(f"invalid numerical qualification measure: {name}")
    return float(value)


def qualification_measures(values: dict, case: dict, *, require_pass=True) -> dict:
    """Recompute all five gates from finite raw observables, without cached flags."""
    residual = _finite(values, "stationary_residual_linf", nonnegative=True)
    pressure = _finite(values, "lower_pressure_rms", nonnegative=True)
    lower = _finite(values, "lower_flux")
    upper = _finite(values, "upper_flux")
    gas = _finite(values, "gas_volume", positive=True)
    surface = _finite(values, "surface_volume", positive=True)
    flux = abs(lower - upper)
    volume = abs(gas / case_geometry(case).volume - 1)
    integral = abs(surface / gas - 1)
    tol = case["tolerances"]
    checks = {"stationary": residual <= tol["newton"],
              "lower_static_pressure": pressure <= tol["pressure_boundary_absolute"],
              "flux": flux <= tol["flux_absolute"],
              "volume": volume <= tol["volume_relative"],
              "volume_integrals": integral <= tol["volume_relative"]}
    measures = {"stationary_residual_linf": residual, "lower_pressure_rms": pressure,
                "flux_absolute_error": flux, "gas_volume": gas, "surface_volume": surface,
                "volume_relative_error": volume, "volume_integral_relative_error": integral}
    if require_pass and not all(checks.values()):
        raise ValueError(f"stationary parent failed numerical qualification: {checks}")
    return {"checks": checks, "measures": measures}


def validate_qualified_summary(summary: dict, case: dict, restart: dict) -> dict:
    """Require a partial completed phase qualifying the exact portable packet."""
    if not isinstance(summary, dict) or not isinstance(restart, dict):
        raise ValueError("qualification summary and restart must be objects")  # noqa: TRY004
    stage = restart.get("stage")
    phase = summary.get("stationary_phase")
    if not isinstance(stage, dict) or not isinstance(phase, dict):
        raise ValueError("qualification requires stage and phase objects")  # noqa: TRY004
    checkpoint = phase.get("verified_checkpoint")
    if not isinstance(checkpoint, dict):
        raise ValueError("qualification requires its verified checkpoint object")  # noqa: TRY004
    index = stage.get("bond_index")
    schedule = stationary_bond_schedule(case)
    if (type(index) is not int or not 0 <= index < len(schedule) - 1
            or stage.get("kind") != "completed_polish"
            or stage.get("bc_mode") not in {"init", "transient", "stationary"}
            or isinstance(stage.get("ca_in"), bool) or stage.get("ca_in") != case["physics"]["ca_in"]
            or isinstance(summary.get("ca_in"), bool) or summary.get("ca_in") != case["physics"]["ca_in"]
            or isinstance(stage.get("bond"), bool) or stage.get("bond") != schedule[index]
            or isinstance(summary.get("bond"), bool) or summary.get("bond") != schedule[index]
            or summary.get("problem") != "finite_gas_bubble"
            or summary.get("azimuthal_stability") is not False
            or summary.get("status") != "phase_completed"
            or summary.get("scientific_status") != "phase_checks_passed"
            or summary.get("phase_completion_reached") is not True
            or summary.get("completion_reached") is not False):
        raise ValueError("parent must be a completed, qualified intermediate Bond phase")
    checks = summary.get("checks")
    if (not isinstance(checks, dict) or set(checks) != CHECK_NAMES
            or any(value is not True for value in checks.values())):
        raise ValueError("parent summary requires all five literal passing checks")
    if (type(phase.get("stop_after_bond_index")) is not int
            or phase["stop_after_bond_index"] != index
            or isinstance(phase.get("attained_bond"), bool)
            or phase.get("attained_bond") != schedule[index]
            or phase.get("case_target_bond") != case["physics"]["bond"]
            or phase.get("case_target_reached") is not False
            or type(checkpoint.get("bond_index")) is not int
            or checkpoint["bond_index"] != index
            or isinstance(checkpoint.get("bond"), bool) or checkpoint.get("bond") != schedule[index]):
        raise ValueError("summary endpoint differs from the selected checkpoint stage")
    relative = checkpoint.get("resume_packet")
    for name in ("parent_manifest", "packet"):
        record = restart.get(name)
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError(f"qualification requires the bound {name} path")  # noqa: TRY004
    runtime = Path(restart["parent_manifest"]["path"]).parent
    if (not isinstance(relative, str) or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or (runtime / relative).resolve() != Path(restart["packet"]["path"]).resolve()):
        raise ValueError("summary does not qualify the exact selected resume packet")
    result = qualification_measures(summary, case)
    for name in ("flux_absolute_error", "volume_relative_error"):
        cached = _finite(summary, name, nonnegative=True)
        if not math.isclose(cached, result["measures"][name], rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"summary cached measure disagrees with its raw observables: {name}")
    return result


def _read_bound_json(record: dict) -> tuple[Path, dict]:
    """Hash and parse the same bytes; malformed policy input is a clean refusal."""
    if (not isinstance(record, dict) or not isinstance(record.get("path"), str)
            or not isinstance(record.get("sha256"), str) or len(record["sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in record["sha256"])):
        raise ValueError("bound JSON requires a path and SHA-256")
    path = Path(record["path"]).expanduser()
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"bound JSON is missing or not a regular file: {path}")
    path = path.resolve(strict=True)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"bound JSON digest mismatch: {path}")

    def nonfinite(value):
        raise ValueError(f"nonfinite JSON value: {value}")

    value = json.loads(raw, parse_constant=nonfinite)
    if not isinstance(value, dict):
        raise ValueError("bound JSON must be an object")  # noqa: TRY004
    return path, value


def qualified_summary(restart: dict, case: dict, digest: str) -> tuple[dict, dict]:

    path = Path(restart["parent_manifest"]["path"]).parent / "summary.json"
    record = {"path": str(path), "sha256": digest}
    _, summary = _read_bound_json(record)
    validate_qualified_summary(summary, case, restart)
    return record, summary


def prepare_transition(packet: Path, policy_path: Path, policy_sha256: str,
                       target_case: dict, target_sha256: str, *, component: dict,
                       environment: dict, stop_index: int | None) -> dict:
    """Bind the private prospective policy to actual source, cases and parent."""
    from runners.run_paper_case import validate_restart

    policy_record = {"path": str(policy_path.expanduser().absolute()), "sha256": policy_sha256}
    _, policy = _read_bound_json(policy_record)
    if policy.get("schema") != LINEAGE_SCHEMA:
        raise ValueError("unsupported corner-transition policy")
    for name in ("original_case", "target_case", "summary", "packet", "parent_manifest", "state"):
        if not isinstance(policy.get(name), dict):
            raise ValueError(f"transition policy requires an object: {name}")  # noqa: TRY004
    if not isinstance(policy.get("meshes"), list):
        raise ValueError("transition policy requires a mesh-record array")  # noqa: TRY004
    _, original = _read_bound_json(policy["original_case"])
    validate_case(original)
    _, target = _read_bound_json(policy["target_case"])
    validate_case(target)
    validate_case_pair(original, target_case)
    if (policy.get("target_case", {}).get("sha256") != target_sha256
            or target != target_case
            or policy.get("current_source_commit") != component["commit"]
            or policy.get("pyoomph_commit") != environment["commit"]
            or policy.get("native_core_sha256") != environment["native_core"]["sha256"]):
        raise ValueError("transition policy does not bind the selected source/case/environment")
    restart = validate_restart(packet, original, policy["original_case"]["sha256"],
        component=component, environment=environment, azimuthal_stability=False,
        corner_transition=True)
    bound = {"packet": restart["packet"], "parent_manifest": restart["parent_manifest"],
             "state": restart["state"], "meshes": restart["meshes"]}
    if (any(policy.get(key) != value for key, value in bound.items())
            or policy.get("parent_source_commit") != restart["compatibility"]["parent_commit"]
            or type(stop_index) is not int or stop_index != restart["stage"]["bond_index"]
            or policy.get("bond_index") != stop_index
            or policy.get("bond") != restart["stage"]["bond"]):
        raise ValueError("transition policy differs from the actual qualified parent or endpoint")
    summary_record, _ = qualified_summary(restart, original, policy.get("summary", {}).get("sha256"))
    if policy.get("summary") != summary_record:
        raise ValueError("transition policy must bind the canonical qualified parent summary")
    return {"schema": LINEAGE_SCHEMA, "policy": policy_record, "original_case": policy["original_case"],
            "target_case": policy["target_case"], "summary": summary_record,
            "restart": restart, "lineage": {"schema": LINEAGE_SCHEMA,
                "policy": policy_record, "original_packet": restart["packet"],
                "original_summary": summary_record, "original_case_sha256": restart["case_sha256"],
                "target_case_sha256": target_sha256, "bond_index": stop_index,
                "bond": restart["stage"]["bond"], "active": True}}


def verify_transition(transition: dict, target_case: dict) -> dict:
    """Recheck every bound input before consuming the old state or remeshing."""
    from runners.run_paper_case import verify_restart_artifacts

    _, policy = _read_bound_json(transition["policy"])
    _, original = _read_bound_json(transition["original_case"])
    _, target = _read_bound_json(transition["target_case"])
    validate_case_pair(original, target_case)
    if target != target_case or policy["summary"] != transition["summary"]:
        raise ValueError("transition case or policy binding changed")
    verify_restart_artifacts(transition["restart"])
    qualified_summary(transition["restart"], original, transition["summary"]["sha256"])
    return original


def validate_variant_parent(restart: dict, case: dict, case_sha256: str, summary_sha256: str) -> dict:
    _, parent = _read_bound_json(restart["parent_manifest"])
    lineage = parent.get("corner_lineage")
    if (not isinstance(lineage, dict) or lineage.get("schema") != LINEAGE_SCHEMA
            or lineage.get("target_case_sha256") != case_sha256 or lineage.get("active") is not True):
        raise ValueError("refined-variant restart lacks its explicit transition lineage")
    _, summary = qualified_summary(restart, case, summary_sha256)
    if summary.get("corner_lineage") != lineage or summary.get("corner_refinement_active") is not True:
        raise ValueError("refined-variant parent lacks active qualified grading")
    return lineage


def _native_measures(problem, case: dict) -> dict:
    from problems.paper_bubble import _stationary_residual

    area = problem.observable("area", "liquid/lower")
    squared = problem.observable("pressure_squared", "liquid/lower")
    valid_pressure = math.isfinite(area) and area > 0 and math.isfinite(squared) and squared >= 0
    values = {"stationary_residual_linf": _stationary_residual(problem),
              "lower_pressure_rms": math.sqrt(squared / area) if valid_pressure else None,
              "lower_port_area": area, "lower_pressure_squared_integral": squared,
              "lower_flux": problem.observable("flux", "liquid/lower"),
              "upper_flux": problem.observable("flux", "liquid/upper"),
              "gas_volume": problem.observable("volume", "gas"),
              "surface_volume": problem.observable("surface_volume", "liquid/interface")}
    try:
        result = qualification_measures(values, case, require_pass=False)
    except ValueError as error:
        # Retain invalid measurements as explicit unknowns in strict JSON too.
        invalid = {key: repr(value) for key, value in values.items()
                   if isinstance(value, float) and not math.isfinite(value)}
        return {**{key: None if key in invalid else value for key, value in values.items()},
                "invalid_measures": invalid, "qualification_error": str(error),
                "checks": dict.fromkeys(CHECK_NAMES, False)}
    return {**values, **result["measures"], "checks": result["checks"]}


def _require_native_checks(values: dict, subject: str) -> None:
    if not all(values["checks"].values()):
        raise ValueError(f"stationary {subject} failed numerical qualification: {values['checks']}")


def _portable_mesh_evidence(output: Path, checkpoint: dict, restart: dict) -> dict:
    """Bind the actual new portable mesh bytes; this is no local-resolution proof."""
    from runners.run_paper_case import _bound_file, sha256_file

    path = output / checkpoint["resume_packet"]
    _, packet = _read_bound_json({"path": str(path), "sha256": sha256_file(path)})
    meshes = packet.get("meshes")
    if not isinstance(meshes, list) or not meshes:
        raise ValueError("transition checkpoint lacks its regenerated mesh records")
    for mesh in meshes:
        actual = _bound_file(mesh, path.parent)
        if not actual.is_relative_to(path.parent):
            raise ValueError("transition checkpoint mesh escapes its portable directory")
    changed = {mesh["sha256"] for mesh in meshes} != {mesh["sha256"] for mesh in restart["meshes"]}
    if not changed:
        raise ValueError("corner transition did not change the retained mesh bytes")
    return {"portable_packet": {"path": str(path), "sha256": sha256_file(path)},
            "parent_meshes": restart["meshes"], "regenerated_meshes": meshes,
            "mesh_bytes_changed": changed,
            "native_layout": packet["roundtrip"]["layout"],
            "claim": "Regenerated native mesh custody; local size and continuum accuracy remain separate checks"}


def execute_transition(case: dict, output: Path, transition: dict) -> dict:
    """Load disabled, qualify, activate, remesh, repolish and qualify at the same Bo."""
    from problems.paper_bubble import (
        _checkpoint_stationary_state,
        _load_stationary_restart,
        build_problem,
        polish_confined_state,
    )
    from runners.run_paper_case import _exclusive_json, _read_json, append_progress

    output = Path(output).resolve()
    manifest = _read_json(output / "run-manifest.json")
    if (manifest.get("corner_transition") != transition
            or manifest.get("corner_lineage") != transition["lineage"]):
        raise ValueError("runner transition manifest must precede native execution")
    original = verify_transition(transition, case)
    restart = transition["restart"]
    index, bond = restart["stage"]["bond_index"], restart["stage"]["bond"]
    with build_problem(case, initial_bond=bond, corner_refinement_active=False) as problem:
        problem.set_output_directory(str(output / "solver"))
        problem.set_linear_solver("superlu")
        problem.set_c_compiler("system")
        problem.initialise()
        original = verify_transition(transition, case)
        _load_stationary_restart(problem, original, output, restart, False)
        before = _native_measures(problem, original)
        _exclusive_json(output / "transition-parent-checks.json", before)
        _require_native_checks(before, "parent")
        verify_transition(transition, case)
        work = {"status": "incomplete", "bond_index": index, "bond": bond}
        try:
            problem._corner_transition_active = True
            problem.activate_corner_refinement()
            append_progress(output, {"event": "corner_transition_remesh_requested", "attempt": 1})
            remeshed = problem.force_remesh()
            work["explicit_remesh_returned"] = remeshed
            if remeshed is not True:
                raise ValueError("explicit corner transition did not regenerate a mesh")
            polish = polish_confined_state(problem, case, output, "corner_transition", initial_relaxation=1.0)
            if problem.corner_remesh_attempts < 1 or problem.corner_remesh_attempts > 3:
                raise ValueError("corner transition exceeded its charged three-remesh allowance")
            if (float(problem.get_global_parameter("Bo").value) != bond
                    or float(problem.get_global_parameter("Ca_in").value) != case["physics"]["ca_in"]):
                raise ValueError("corner transition changed physical forcing")
            values = _native_measures(problem, case)
            _exclusive_json(output / "transition-target-checks.json", values)
            _require_native_checks(values, "refined target")
            checkpoint = _checkpoint_stationary_state(problem, case, output, index, False)
            # Check the restored checkpoint too; a successful write alone is insufficient.
            values = _native_measures(problem, case)
            _exclusive_json(output / "transition-restored-checks.json", values)
            _require_native_checks(values, "restored refined target")
            if not problem._paper_mesh_template._get_template().corner_refinement_active:
                raise ValueError("portable round trip lost declared corner grading")
            mesh_evidence = _portable_mesh_evidence(output, checkpoint, restart)
            work["mesh_generation"] = mesh_evidence
            work["status"] = "qualified"
        finally:
            problem._corner_transition_active = False
            _exclusive_json(output / "corner-transition-work.json", {**work,
                "remesh_attempts": problem.corner_remesh_attempts})
        append_progress(output, {"event": "corner_transition_qualified", "bond_index": index,
            "bond": bond, "remesh_attempts": problem.corner_remesh_attempts, "checks": values["checks"]})
        return {"status": "phase_completed", "scientific_status": "phase_checks_passed",
            "completion_reached": False, "phase_completion_reached": True,
            "problem": "finite_gas_bubble", "azimuthal_stability": False,
            "bond": bond, "ca_in": case["physics"]["ca_in"], **values,
            "corner_refinement_active": True, "corner_lineage": transition["lineage"],
            "corner_remesh_attempts": problem.corner_remesh_attempts,
            "mesh_generation": mesh_evidence,
            "route": [{"restart": restart["stage"]}, polish, checkpoint],
            "checkpoint": str(Path(checkpoint["resume_packet"]).with_name("state.dump")),
            "stationary_phase": {"stop_after_bond_index": index, "attained_bond": bond,
                "case_target_bond": case["physics"]["bond"], "case_target_reached": False,
                "verified_checkpoint": checkpoint}}
