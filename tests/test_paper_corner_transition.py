"""Software contracts for corner-transition case and parent metadata gates.

Summary quantities and checkpoint paths below are synthetic software fixtures.
These tests do not construct a native problem or establish scientific validity.
"""

from __future__ import annotations

import builtins
import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from problems import paper_bubble as model
from runners import paper_corner_transition as transition

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "validation/herradaEtAl_paper_model/cases"
CHECK_NAMES = {
    "stationary", "lower_static_pressure", "flux", "volume", "volume_integrals",
}


@pytest.fixture
def case_pair():
    """Use the declared cases, without manufacturing a replacement case contract."""
    return tuple(json.loads((CASES / name).read_text(encoding="utf-8")) for name in (
        "h15-bo1p56.json", "h15-bo1p56-corner-q4.json"))


def set_field(record, path, value):
    for name in path[:-1]:
        record = record[name]
    record[path[-1]] = value


def test_case_pair_accepts_only_the_declared_template_change(case_pair):
    original, target = case_pair
    before = copy.deepcopy(case_pair)
    expected = copy.deepcopy(original)
    expected["mesh"]["template"] = "PaperCornerRefinedMesh"
    assert target == expected
    assert transition.validate_case_pair(original, target) is None
    assert case_pair == before
    # The new numerical case must retain its own identity in provenance.
    original_bytes = (CASES / "h15-bo1p56.json").read_bytes()
    target_bytes = (CASES / "h15-bo1p56-corner-q4.json").read_bytes()
    assert hashlib.sha256(original_bytes).digest() != hashlib.sha256(target_bytes).digest()


def test_case_pair_compares_semantics_independently_of_mapping_order(case_pair):
    original, target = case_pair
    target = dict(reversed(list(target.items())))
    target["mesh"] = dict(reversed(list(target["mesh"].items())))
    assert transition.validate_case_pair(original, target) is None


@pytest.mark.parametrize("side", [0, 1], ids=["original", "target"])
@pytest.mark.parametrize("path,value", [
    (("physics", "bond"), 1.55),
    (("physics", "ca_in"), 0.03),
    (("physics", "gas_density_ratio"), 0.001),
    (("physics", "gas_viscosity_ratio"), 0.00002),
    (("physics", "r0"), True),
    (("physics", "domain_over_r"), 16.0),
    (("physics", "upper_tip_over_r"), 9.0),
    (("physics", "seed_radius_over_tube"), 0.75),
    (("tolerances", "newton"), 1e-7),
    (("tolerances", "pressure_boundary_absolute"), 2e-6),
    (("tolerances", "flux_absolute"), 2e-8),
    (("tolerances", "volume_relative"), 2e-6),
    (("solve", "initial_bond"), 0.1),
    (("solve", "bond_step"), 0.05),
    (("solve", "max_bond_steps"), 40),
    (("solve", "max_newton_iterations"), 41),
    (("solve", "relax_time"), 9.0),
    (("solve", "start_step"), 0.0002),
    (("pressure", "reference"), "upper_static_zero"),
    (("pressure", "body_force"), "liquid_only"),
    (("boundaries", "lower"), "poiseuille"),
    (("boundaries", "lower_tangential"), "free_velocity"),
    (("geometry", "frame"), "laboratory"),
    (("geometry", "coordinates"), ["z", "r"]),
    (("case_id",), "different_case"),
    (("nondimensionalization", "liquid_viscosity"), 2.0),
    (("closure", "gas_volume"), "unconstrained"),
    (("mesh", "bulk_resolution"), 0.04),
    (("mesh", "film_elements"), 8.0),
    (("mesh", "remeshing"), False),
    (("output", "cadence"), 2.0),
    (("output", "write_states"), False),
    (("completion", "value"), "transient_plateau"),
], ids=lambda value: ".".join(value) if isinstance(value, tuple) else None)
def test_case_pair_rejects_any_other_semantic_change(case_pair, side, path, value):
    set_field(case_pair[side], path, value)
    with pytest.raises(ValueError):
        transition.validate_case_pair(*case_pair)


@pytest.mark.parametrize("side", [0, 1], ids=["original", "target"])
@pytest.mark.parametrize("section,key", [
    (None, "case_id"), ("physics", "ca_in"), ("mesh", "bulk_resolution"),
    ("solve", "bond_step"), ("tolerances", "pressure_boundary_absolute"),
])
@pytest.mark.parametrize("damage", ["extra", "missing"])
def test_case_pair_rejects_extra_or_missing_fields(case_pair, side, section, key, damage):
    record = case_pair[side] if section is None else case_pair[side][section]
    if damage == "extra":
        record["undeclared_option"] = "software fixture"
    else:
        del record[key]
    with pytest.raises(ValueError):
        transition.validate_case_pair(*case_pair)


@pytest.mark.parametrize("side,value", [
    (0, "PaperCornerRefinedMesh"), (0, "PaperTubeMesh"),
    (1, "PaperTwoPhaseMesh"), (1, "PaperTubeMesh"), (1, None),
])
def test_case_pair_rejects_wrong_template_direction(case_pair, side, value):
    case_pair[side]["mesh"]["template"] = value
    with pytest.raises(ValueError):
        transition.validate_case_pair(*case_pair)


@pytest.mark.parametrize("problem", ["static_laplace", "bare_tube", None])
def test_case_pair_requires_finite_gas_even_when_problem_fields_agree(case_pair, problem):
    for case in case_pair:
        case["physics"]["problem"] = problem
    with pytest.raises(ValueError):
        transition.validate_case_pair(*case_pair)


@pytest.mark.parametrize("side", [0, 1], ids=["original", "target"])
@pytest.mark.parametrize("invalid", [None, [], "case", True])
def test_case_pair_requires_two_case_objects(case_pair, side, invalid):
    arguments = list(case_pair)
    arguments[side] = invalid
    with pytest.raises(ValueError):
        transition.validate_case_pair(*arguments)


@pytest.fixture
def qualified_parent(case_pair, tmp_path):
    """A completed intermediate phase, with no state or manifest files on disk."""
    case = case_pair[0]
    parent = tmp_path / "parent"
    packet = parent / "checkpoints" / "bond_005" / "resume.json"
    state = packet.with_name("state.dump")
    bond = model.stationary_bond_schedule(case)[5]
    volume = model.case_geometry(case).volume
    restart = {
        "stage": {"kind": "completed_polish", "bond_index": 5, "bond": bond,
                  "ca_in": case["physics"]["ca_in"], "bc_mode": "stationary"},
        "parent_manifest": {"path": str(parent / "run-manifest.json")},
        "packet": {"path": str(packet)},
        "state": {"path": str(state), "sha256": "a" * 64},
    }
    summary = {
        "status": "phase_completed", "scientific_status": "phase_checks_passed",
        "completion_reached": False, "phase_completion_reached": True,
        "problem": "finite_gas_bubble", "ca_in": case["physics"]["ca_in"],
        "azimuthal_stability": False,
        "bond": bond, "stationary_residual_linf": 1e-9, "lower_pressure_rms": 5e-7,
        "lower_flux": 0.01, "upper_flux": 0.01, "flux_absolute_error": 0.0,
        "gas_volume": volume, "surface_volume": volume, "volume_relative_error": 0.0,
        "checks": dict.fromkeys(CHECK_NAMES, True),
        "stationary_phase": {
            "stop_after_bond_index": 5, "attained_bond": bond,
            "case_target_bond": case["physics"]["bond"], "case_target_reached": False,
            "verified_checkpoint": {
                "bond_index": 5, "bond": bond,
                "resume_packet": "checkpoints/bond_005/resume.json",
            },
        },
    }
    return SimpleNamespace(case=case, summary=summary, restart=restart)


def validate_parent(parent):
    return transition.validate_qualified_summary(parent.summary, parent.case, parent.restart)


def set_parent_stage(parent, index, bond):
    """Change all agreeing phase coordinates to isolate the ladder gate."""
    parent.restart["stage"].update(bond_index=index, bond=bond)
    parent.summary["bond"] = bond
    phase = parent.summary["stationary_phase"]
    phase.update(stop_after_bond_index=index, attained_bond=bond)
    phase["verified_checkpoint"].update(bond_index=index, bond=bond)
    relative = f"checkpoints/bond_{index:03d}/resume.json"
    phase["verified_checkpoint"]["resume_packet"] = relative
    base = Path(parent.restart["parent_manifest"]["path"]).parent
    parent.restart["packet"]["path"] = str(base / relative)
    parent.restart["state"]["path"] = str((base / relative).with_name("state.dump"))


def test_qualified_parent_returns_exact_checks_and_independent_measures(qualified_parent):
    parent = qualified_parent
    tolerance = parent.case["tolerances"]
    volume = model.case_geometry(parent.case).volume
    summary = parent.summary
    summary["lower_flux"] += tolerance["flux_absolute"] / 4
    summary["gas_volume"] = volume * (1 + tolerance["volume_relative"] / 4)
    summary["surface_volume"] = summary["gas_volume"] * (1 + tolerance["volume_relative"] / 4)
    summary["flux_absolute_error"] = abs(summary["lower_flux"] - summary["upper_flux"])
    summary["volume_relative_error"] = abs(summary["gas_volume"] / volume - 1)
    before = copy.deepcopy((summary, parent.case, parent.restart))
    result = validate_parent(parent)
    assert set(result["checks"]) == CHECK_NAMES
    assert all(value is True for value in result["checks"].values())
    expected = {
        "stationary_residual_linf": summary["stationary_residual_linf"],
        "lower_pressure_rms": summary["lower_pressure_rms"],
        "flux_absolute_error": abs(summary["lower_flux"] - summary["upper_flux"]),
        "gas_volume": summary["gas_volume"], "surface_volume": summary["surface_volume"],
        "volume_relative_error": abs(summary["gas_volume"] / volume - 1),
        "volume_integral_relative_error": abs(summary["surface_volume"] / summary["gas_volume"] - 1),
    }
    for name, value in expected.items():
        assert not isinstance(result["measures"][name], bool)
        assert math.isfinite(result["measures"][name])
        assert result["measures"][name] == pytest.approx(value, rel=1e-12, abs=0)
    assert (summary, parent.case, parent.restart) == before


def test_qualified_parent_validation_reads_no_files(qualified_parent, monkeypatch):
    def forbidden_read(*args, **kwargs):
        raise AssertionError("metadata validation attempted a filesystem read")

    with monkeypatch.context() as guard:
        guard.setattr(builtins, "open", forbidden_read)
        guard.setattr(Path, "open", forbidden_read)
        guard.setattr(Path, "read_bytes", forbidden_read)
        guard.setattr(Path, "read_text", forbidden_read)
        result = validate_parent(qualified_parent)
    assert result["checks"] == dict.fromkeys(CHECK_NAMES, True)


@pytest.mark.parametrize("field,tolerance", [
    ("stationary_residual_linf", "newton"),
    ("lower_pressure_rms", "pressure_boundary_absolute"),
])
def test_original_residual_and_pressure_thresholds_are_inclusive(qualified_parent, field, tolerance):
    qualified_parent.summary[field] = qualified_parent.case["tolerances"][tolerance]
    assert validate_parent(qualified_parent)["checks"] == dict.fromkeys(CHECK_NAMES, True)


@pytest.mark.parametrize("supplied_flag", [False, True])
def test_failed_pressure_phase_cannot_qualify_at_next_bond(qualified_parent, supplied_flag):
    parent = qualified_parent
    set_parent_stage(parent, 6, model.stationary_bond_schedule(parent.case)[6])
    parent.summary["lower_pressure_rms"] = 2 * parent.case["tolerances"]["pressure_boundary_absolute"]
    parent.summary["checks"]["lower_static_pressure"] = supplied_flag
    with pytest.raises(ValueError):
        validate_parent(parent)


@pytest.mark.parametrize("failed_gate", ["stationary", "flux", "volume", "volume_integrals"])
def test_true_flags_and_zero_cached_errors_cannot_hide_failed_numeric_gates(qualified_parent, failed_gate):
    parent = qualified_parent
    summary, tolerance = parent.summary, parent.case["tolerances"]
    if failed_gate == "stationary":
        summary["stationary_residual_linf"] = 2 * tolerance["newton"]
    elif failed_gate == "flux":
        summary["lower_flux"] += 2 * tolerance["flux_absolute"]
    elif failed_gate == "volume":
        summary["gas_volume"] *= 1 + 2 * tolerance["volume_relative"]
        summary["surface_volume"] = summary["gas_volume"]
    else:
        summary["surface_volume"] *= 1 + 2 * tolerance["volume_relative"]
    assert all(value is True for value in summary["checks"].values())
    assert summary["flux_absolute_error"] == summary["volume_relative_error"] == 0
    with pytest.raises(ValueError):
        validate_parent(parent)


@pytest.mark.parametrize("failed_gate", ["flux", "volume", "volume_integrals"])
def test_coherent_reported_errors_cannot_bypass_numeric_thresholds(qualified_parent, failed_gate):
    parent = qualified_parent
    summary, tolerance = parent.summary, parent.case["tolerances"]
    if failed_gate == "flux":
        summary["lower_flux"] += 2 * tolerance["flux_absolute"]
    elif failed_gate == "volume":
        summary["gas_volume"] *= 1 + 2 * tolerance["volume_relative"]
        summary["surface_volume"] = summary["gas_volume"]
    else:
        summary["surface_volume"] *= 1 + 2 * tolerance["volume_relative"]
    summary["flux_absolute_error"] = abs(summary["lower_flux"] - summary["upper_flux"])
    summary["volume_relative_error"] = abs(summary["gas_volume"] / model.case_geometry(parent.case).volume - 1)
    with pytest.raises(ValueError):
        validate_parent(parent)


@pytest.mark.parametrize("field,tolerance", [
    ("flux_absolute_error", "flux_absolute"), ("volume_relative_error", "volume_relative"),
])
def test_cached_errors_must_agree_with_raw_quantities(qualified_parent, field, tolerance):
    qualified_parent.summary[field] = qualified_parent.case["tolerances"][tolerance] / 2
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("field", [
    "stationary_residual_linf", "lower_pressure_rms", "lower_flux", "upper_flux",
    "gas_volume", "surface_volume", "flux_absolute_error", "volume_relative_error",
])
@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf, True, False, None, "0"])
def test_measures_must_be_finite_numbers_excluding_booleans(qualified_parent, field, invalid):
    qualified_parent.summary[field] = invalid
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("field", [
    "stationary_residual_linf", "lower_pressure_rms", "flux_absolute_error", "volume_relative_error",
])
def test_norms_cannot_be_negative(qualified_parent, field):
    qualified_parent.summary[field] = -1e-12
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_gas_volume_must_be_positive(qualified_parent, value):
    qualified_parent.summary["gas_volume"] = value
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("field", [
    "stationary_residual_linf", "lower_pressure_rms", "lower_flux", "upper_flux",
    "gas_volume", "surface_volume", "flux_absolute_error", "volume_relative_error",
])
def test_missing_measures_refuse(qualified_parent, field):
    del qualified_parent.summary[field]
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("name", sorted(CHECK_NAMES))
@pytest.mark.parametrize("value", [False, 1, "true", None])
def test_each_original_check_must_be_literal_true(qualified_parent, name, value):
    qualified_parent.summary["checks"][name] = value
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("damage", ["missing", "extra", "null", "list"])
def test_checks_require_exactly_the_original_five_keys(qualified_parent, damage):
    if damage == "missing":
        del qualified_parent.summary["checks"]["flux"]
    elif damage == "extra":
        qualified_parent.summary["checks"]["additional_check"] = True
    elif damage == "null":
        qualified_parent.summary["checks"] = None
    else:
        qualified_parent.summary["checks"] = [True] * 5
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("field,value", [
    ("status", "completed"), ("status", "failed"), ("status", None),
    ("scientific_status", "checks_passed"), ("scientific_status", "checks_failed"),
    ("completion_reached", True), ("completion_reached", 0), ("completion_reached", None),
    ("phase_completion_reached", False), ("phase_completion_reached", 1),
    ("phase_completion_reached", None),
])
def test_only_an_explicitly_completed_intermediate_phase_qualifies(qualified_parent, field, value):
    qualified_parent.summary[field] = value
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("field", [
    "status", "scientific_status", "completion_reached", "phase_completion_reached",
])
def test_phase_qualification_flags_must_be_present(qualified_parent, field):
    del qualified_parent.summary[field]
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("path,value", [
    (("stage", "kind"), "pending_polish"),
    (("stage", "kind"), None),
    (("stage", "bond_index"), 4),
    (("stage", "bond_index"), True),
    (("stage", "bond_index"), 5.0),
    (("stage", "bond_index"), -1),
    (("stage", "bond_index"), None),
    (("stage", "bond"), 0.4),
    (("stage", "bond"), True),
    (("stage", "bond"), math.nan),
    (("stage", "ca_in"), 0.03),
    (("stage", "bc_mode"), "unknown"),
])
def test_restart_stage_must_identify_the_exact_completed_polish(qualified_parent, path, value):
    set_field(qualified_parent.restart, path, value)
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("path,value", [
    (("bond",), 0.4),
    (("bond",), True),
    (("bond",), math.inf),
    (("stationary_phase", "stop_after_bond_index"), 4),
    (("stationary_phase", "stop_after_bond_index"), 5.0),
    (("stationary_phase", "attained_bond"), 0.4),
    (("stationary_phase", "case_target_bond"), 1.5),
    (("stationary_phase", "case_target_reached"), True),
    (("stationary_phase", "case_target_reached"), 0),
    (("stationary_phase", "verified_checkpoint", "bond_index"), 4),
    (("stationary_phase", "verified_checkpoint", "bond_index"), 5.0),
    (("stationary_phase", "verified_checkpoint", "bond_index"), True),
    (("stationary_phase", "verified_checkpoint", "bond"), 0.4),
    (("stationary_phase", "verified_checkpoint", "bond"), None),
    (("stationary_phase", "verified_checkpoint", "bond"), True),
])
def test_summary_coordinates_must_agree_with_exact_restart_stage(qualified_parent, path, value):
    set_field(qualified_parent.summary, path, value)
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


def test_correlated_metadata_cannot_invent_an_off_ladder_bond(qualified_parent):
    set_parent_stage(qualified_parent, 5, 0.55)
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


def test_correlated_metadata_cannot_change_the_exact_bond_index(qualified_parent):
    set_parent_stage(qualified_parent, 4, 0.5)
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("container,path", [
    ("restart", ("stage", "bond")),
    ("restart", ("stage", "bond_index")),
    ("summary", ("bond",)),
    ("summary", ("stationary_phase", "verified_checkpoint", "bond")),
    ("summary", ("stationary_phase", "verified_checkpoint", "bond_index")),
])
def test_false_is_not_a_numeric_zero_in_otherwise_matching_stage_metadata(
        qualified_parent, container, path):
    set_parent_stage(qualified_parent, 0, 0.0)
    set_field(getattr(qualified_parent, container), path, False)
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


def test_equal_boolean_fluxes_cannot_pass_as_numeric_zero(qualified_parent):
    qualified_parent.summary.update(lower_flux=False, upper_flux=False)
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


def test_target_checkpoint_cannot_be_relabelled_as_an_intermediate_phase(qualified_parent):
    schedule = model.stationary_bond_schedule(qualified_parent.case)
    set_parent_stage(qualified_parent, len(schedule) - 1, schedule[-1])
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("value", [
    "/checkpoints/bond_005/resume.json", "../checkpoints/bond_005/resume.json",
    "checkpoints/../checkpoints/bond_005/resume.json", "checkpoints/bond_004/resume.json",
    "checkpoints/bond_005/other.json", "", None, 5,
])
def test_verified_resume_packet_must_be_relative_without_traversal_and_identify_same_packet(
        qualified_parent, value):
    qualified_parent.summary["stationary_phase"]["verified_checkpoint"]["resume_packet"] = value
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


def test_absolute_path_to_the_correct_packet_still_refuses(qualified_parent):
    checkpoint = qualified_parent.summary["stationary_phase"]["verified_checkpoint"]
    checkpoint["resume_packet"] = qualified_parent.restart["packet"]["path"]
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("container,path", [
    ("summary", ("stationary_phase",)),
    ("summary", ("stationary_phase", "verified_checkpoint")),
    ("restart", ("stage",)),
    ("restart", ("packet",)),
    ("restart", ("parent_manifest",)),
])
def test_null_metadata_sections_refuse_with_value_error(qualified_parent, container, path):
    set_field(getattr(qualified_parent, container), path, None)
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("container,path", [
    ("summary", ("stationary_phase", "verified_checkpoint", "bond")),
    ("summary", ("stationary_phase", "verified_checkpoint", "bond_index")),
    ("summary", ("stationary_phase", "verified_checkpoint", "resume_packet")),
    ("restart", ("stage", "bond")), ("restart", ("stage", "bond_index")),
    ("restart", ("packet", "path")), ("restart", ("parent_manifest", "path")),
])
def test_missing_checkpoint_metadata_refuses(qualified_parent, container, path):
    record = getattr(qualified_parent, container)
    for name in path[:-1]:
        record = record[name]
    del record[path[-1]]
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)


@pytest.mark.parametrize("container", ["summary", "restart"])
@pytest.mark.parametrize("invalid", [None, [], True])
def test_parent_metadata_must_be_objects(qualified_parent, container, invalid):
    setattr(qualified_parent, container, invalid)
    with pytest.raises(ValueError):
        validate_parent(qualified_parent)
