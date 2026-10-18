"""Software contracts for canonical variant admission and CLI dispatch.

All parent files, provenance and summaries are synthetic software fixtures.
No native problem, source-provenance check or scientific result is exercised.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from problems import paper_bubble as model
from runners import paper_corner_transition as transition
from runners import run_paper_case as runner

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "validation/herradaEtAl_paper_model/cases"
CHECK_NAMES = {"stationary", "lower_static_pressure", "flux", "volume", "volume_integrals"}


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def variant_parent(tmp_path):
    case_path = CASES / "h15-bo1p56-corner-q4.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    case_sha256 = file_digest(case_path)
    parent = tmp_path / "parent"
    parent.mkdir()
    manifest_path = parent / "run-manifest.json"
    summary_path = parent / "summary.json"
    packet_path = parent / "checkpoints/bond_005/resume.json"
    bond = model.stationary_bond_schedule(case)[5]
    volume = model.case_geometry(case).volume
    lineage = {
        "schema": transition.LINEAGE_SCHEMA, "target_case_sha256": case_sha256,
        "original_case_sha256": "1" * 64, "bond_index": 5, "bond": bond, "active": True,
    }
    restart = {
        "stage": {"kind": "completed_polish", "bond_index": 5, "bond": bond,
                  "ca_in": case["physics"]["ca_in"], "bc_mode": "init"},
        "parent_manifest": {"path": str(manifest_path)},
        "packet": {"path": str(packet_path)},
        "state": {"path": str(packet_path.with_name("state.dump")), "sha256": "a" * 64},
    }
    manifest = {"corner_lineage": copy.deepcopy(lineage)}
    summary = {
        "status": "phase_completed", "scientific_status": "phase_checks_passed",
        "completion_reached": False, "phase_completion_reached": True,
        "problem": "finite_gas_bubble", "azimuthal_stability": False,
        "ca_in": case["physics"]["ca_in"], "bond": bond,
        "stationary_residual_linf": 1e-9, "lower_pressure_rms": 5e-7,
        "lower_flux": 0.01, "upper_flux": 0.01, "flux_absolute_error": 0.0,
        "gas_volume": volume, "surface_volume": volume, "volume_relative_error": 0.0,
        "checks": dict.fromkeys(CHECK_NAMES, True),
        "corner_lineage": copy.deepcopy(lineage), "corner_refinement_active": True,
        "stationary_phase": {
            "stop_after_bond_index": 5, "attained_bond": bond,
            "case_target_bond": case["physics"]["bond"], "case_target_reached": False,
            "verified_checkpoint": {"bond_index": 5, "bond": bond,
                                    "resume_packet": "checkpoints/bond_005/resume.json"},
        },
    }
    write_json(manifest_path, manifest)
    restart["parent_manifest"]["sha256"] = file_digest(manifest_path)
    write_json(summary_path, summary)
    return SimpleNamespace(
        case=case, case_path=case_path, case_sha256=case_sha256, parent=parent,
        manifest=manifest, manifest_path=manifest_path, summary=summary,
        summary_path=summary_path, summary_sha256=file_digest(summary_path),
        restart=restart, lineage=lineage)


def admit(parent):
    return transition.validate_variant_parent(
        parent.restart, parent.case, parent.case_sha256, parent.summary_sha256)


def test_variant_parent_accepts_the_canonical_digest_bound_summary_chain(variant_parent):
    parent = variant_parent
    before = copy.deepcopy((parent.restart, parent.case, parent.manifest, parent.summary))
    assert admit(parent) == parent.lineage
    assert file_digest(parent.summary_path) == parent.summary_sha256
    assert (parent.restart, parent.case, parent.manifest, parent.summary) == before


@pytest.mark.parametrize("damage", [
    "missing_lineage", "wrong_schema", "wrong_target_hash", "inactive_lineage",
    "numeric_lineage_active", "missing_summary_lineage", "different_summary_lineage",
    "inactive_summary", "numeric_summary_active", "wrong_summary_hash",
    "missing_summary_hash", "wrong_selected_packet", "failed_raw_pressure",
])
def test_variant_parent_refuses_an_unqualified_canonical_chain(variant_parent, damage):
    parent = variant_parent
    if damage == "missing_lineage":
        del parent.manifest["corner_lineage"]
    elif damage == "wrong_schema":
        parent.manifest["corner_lineage"]["schema"] = "unsupported-lineage"
    elif damage == "wrong_target_hash":
        parent.manifest["corner_lineage"]["target_case_sha256"] = "0" * 64
    elif damage == "inactive_lineage":
        parent.manifest["corner_lineage"]["active"] = False
    elif damage == "numeric_lineage_active":
        parent.manifest["corner_lineage"]["active"] = 1
    elif damage == "missing_summary_lineage":
        del parent.summary["corner_lineage"]
    elif damage == "different_summary_lineage":
        parent.summary["corner_lineage"]["original_case_sha256"] = "2" * 64
    elif damage == "inactive_summary":
        parent.summary["corner_refinement_active"] = False
    elif damage == "numeric_summary_active":
        parent.summary["corner_refinement_active"] = 1
    elif damage == "wrong_selected_packet":
        parent.restart["packet"]["path"] = str(parent.parent / "checkpoints/bond_004/resume.json")
    elif damage == "failed_raw_pressure":
        parent.summary["lower_pressure_rms"] = 2 * parent.case["tolerances"]["pressure_boundary_absolute"]
        assert parent.summary["checks"]["lower_static_pressure"] is True
    write_json(parent.manifest_path, parent.manifest)
    parent.restart["parent_manifest"]["sha256"] = file_digest(parent.manifest_path)
    write_json(parent.summary_path, parent.summary)
    parent.summary_sha256 = file_digest(parent.summary_path)
    if damage == "wrong_summary_hash":
        parent.summary_sha256 = "0" * 64
    elif damage == "missing_summary_hash":
        parent.summary_sha256 = None
    with pytest.raises(ValueError):
        admit(parent)


def test_another_valid_summary_cannot_replace_the_canonical_summary(variant_parent):
    parent = variant_parent
    other = parent.parent / "other-summary.json"
    write_json(other, parent.summary)
    parent.summary["lower_pressure_rms"] = 2 * parent.case["tolerances"]["pressure_boundary_absolute"]
    write_json(parent.summary_path, parent.summary)
    parent.summary_sha256 = file_digest(other)
    with pytest.raises(ValueError):
        admit(parent)


@pytest.fixture
def cli_guard(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("CLI refusal reached provenance or native admission")

    for name in ("component_revision", "pyoomph_revision", "validate_restart", "run_model"):
        monkeypatch.setattr(runner, name, forbidden)
    monkeypatch.setattr(transition, "prepare_transition", forbidden)
    monkeypatch.setattr(transition, "validate_variant_parent", forbidden)
    monkeypatch.setattr(model, "build_problem", forbidden)
    return SimpleNamespace(
        out=tmp_path / "output", packet=tmp_path / "resume.json",
        policy=tmp_path / "policy.json", digest="3" * 64,
        corner=CASES / "h15-bo1p56-corner-q4.json", original=CASES / "h15-bo1p56.json")


@pytest.mark.parametrize("combination", [
    "restart_and_transition", "az_and_transition", "missing_policy",
    "missing_policy_digest", "missing_policy_and_digest", "policy_without_transition",
    "digest_without_transition", "summary_digest_with_transition", "transition_on_original",
    "summary_digest_on_original_restart", "summary_digest_without_restart",
    "corner_restart_without_summary_digest",
])
def test_cli_rejects_incompatible_or_unbound_admission_options(cli_guard, combination):
    fixture = cli_guard
    case = fixture.corner
    complete_transition = ["--corner-transition-from", str(fixture.packet),
                           "--corner-transition-policy", str(fixture.policy),
                           "--corner-transition-policy-sha256", fixture.digest]
    if combination == "restart_and_transition":
        options = [*complete_transition, "--restart-from", str(fixture.packet)]
    elif combination == "az_and_transition":
        options = [*complete_transition, "--azimuthal-stability"]
    elif combination == "missing_policy":
        options = ["--corner-transition-from", str(fixture.packet),
                   "--corner-transition-policy-sha256", fixture.digest]
    elif combination == "missing_policy_digest":
        options = ["--corner-transition-from", str(fixture.packet),
                   "--corner-transition-policy", str(fixture.policy)]
    elif combination == "missing_policy_and_digest":
        options = ["--corner-transition-from", str(fixture.packet)]
    elif combination == "policy_without_transition":
        options = ["--corner-transition-policy", str(fixture.policy)]
    elif combination == "digest_without_transition":
        options = ["--corner-transition-policy-sha256", fixture.digest]
    elif combination == "summary_digest_with_transition":
        options = [*complete_transition, "--qualified-parent-summary-sha256", fixture.digest]
    elif combination == "transition_on_original":
        case = fixture.original
        options = complete_transition
    elif combination == "summary_digest_on_original_restart":
        case = fixture.original
        options = ["--restart-from", str(fixture.packet),
                   "--qualified-parent-summary-sha256", fixture.digest]
    elif combination == "summary_digest_without_restart":
        options = ["--qualified-parent-summary-sha256", fixture.digest]
    else:
        options = ["--restart-from", str(fixture.packet)]
    with pytest.raises(SystemExit) as raised:
        runner.main([str(case), "--out", str(fixture.out), *options])
    assert raised.value.code == 2
    assert not fixture.out.exists()


def test_corner_check_without_restart_is_explicitly_case_only(cli_guard, capsys):
    assert runner.main([str(cli_guard.corner), "--check"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "checked"
    assert report["scope"] == "case_only"
    assert report["native_admission"] is False
    assert not cli_guard.out.exists()


def test_cli_binds_prepared_transition_before_dispatch_and_propagates_lineage(tmp_path, monkeypatch):
    case_path = CASES / "h15-bo1p56-corner-q4.json"
    case = json.loads(case_path.read_text(encoding="utf-8"))
    digest = file_digest(case_path)
    output = tmp_path / "output"
    packet, policy = tmp_path / "resume.json", tmp_path / "policy.json"
    policy_digest = "4" * 64
    bond = model.stationary_bond_schedule(case)[5]
    lineage = {"schema": transition.LINEAGE_SCHEMA, "target_case_sha256": digest,
               "active": True, "bond_index": 5, "bond": bond}
    prepared = {"schema": transition.LINEAGE_SCHEMA, "lineage": lineage,
                "restart": {"stage": {"kind": "completed_polish", "bond_index": 5, "bond": bond}},
                "policy": {"path": str(policy), "sha256": policy_digest}}
    component = {"commit": "1" * 40, "clean": True}
    environment = {"commit": model.PYOOMPH_COMMIT,
                   "native_core": {"path": "mock-native-core.so", "sha256": "5" * 64}}
    dispatches = []

    def prepare(selected, policy_path, selected_digest, target, target_digest, *,
                component: dict, environment: dict, stop_index):
        assert selected == packet
        assert policy_path == policy
        assert selected_digest == policy_digest
        assert target == case
        assert target_digest == digest
        assert component["commit"] == "1" * 40
        assert environment["native_core"]["sha256"] == "5" * 64
        assert stop_index == 5
        return prepared

    def execute(target, destination, declaration):
        # The real runner has already written both manifest bindings and its start event.
        manifest = json.loads((destination / "run-manifest.json").read_text(encoding="utf-8"))
        assert manifest["corner_transition"] == declaration == prepared
        assert manifest["corner_lineage"] == lineage
        rows = [json.loads(line) for line in (destination / "progress.jsonl").read_text().splitlines()]
        assert rows[0]["event"] == "start"
        dispatches.append((target, destination, declaration))
        return {"status": "phase_completed", "scientific_status": "phase_checks_passed",
                "completion_reached": False, "phase_completion_reached": True,
                "checks": dict.fromkeys(CHECK_NAMES, True)}

    def forbidden_native(*args, **kwargs):
        pytest.fail("prepared corner dispatch reached the generic native model")

    monkeypatch.setattr(runner, "component_revision", lambda: component)
    monkeypatch.setattr(runner, "pyoomph_revision", lambda: environment)
    monkeypatch.setattr(runner, "require_clean_source", lambda value: None)
    monkeypatch.setattr(runner, "require_pinned_environment", lambda value: None)
    monkeypatch.setattr(transition, "prepare_transition", prepare)
    monkeypatch.setattr(transition, "execute_transition", execute)
    monkeypatch.setattr(model, "run_model", forbidden_native)
    monkeypatch.setattr(model, "build_problem", forbidden_native)
    assert runner.main([
        str(case_path), "--out", str(output), "--stop-after-bond-index", "5",
        "--corner-transition-from", str(packet), "--corner-transition-policy", str(policy),
        "--corner-transition-policy-sha256", policy_digest,
    ]) == 0
    assert len(dispatches) == 1
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["corner_lineage"] == lineage
    assert summary["phase_completion_reached"] is True


@pytest.fixture
def mocked_state_imports(monkeypatch):
    """Replace the import boundary; no native module is imported or constructed."""
    for name in ("pyoomph", "pyoomph.output", "pyoomph.output.states"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)

    def forbidden_copy(*args, **kwargs):
        pytest.fail("preamble refusal attempted to copy a native state")

    monkeypatch.setattr(sys.modules["pyoomph.output.states"], "copy_state_file", forbidden_copy,
                        raising=False)


@pytest.mark.parametrize("damage", ["missing_restart", "different_restart", "different_lineage"])
def test_model_corner_preamble_refuses_unbound_restart_or_lineage_before_build(
        variant_parent, mocked_state_imports, tmp_path, monkeypatch, damage):
    parent = variant_parent
    output = tmp_path / "child"
    output.mkdir()
    manifest = {
        "case_sha256": parent.case_sha256,
        "qualified_parent_summary_sha256": parent.summary_sha256,
        "restart": copy.deepcopy(parent.restart), "corner_lineage": copy.deepcopy(parent.lineage),
    }
    if damage == "missing_restart":
        del manifest["restart"]
    elif damage == "different_restart":
        manifest["restart"]["packet"]["path"] = str(tmp_path / "another-resume.json")
    else:
        manifest["corner_lineage"]["original_case_sha256"] = "6" * 64
    write_json(output / "run-manifest.json", manifest)
    builds = []

    def forbidden_build(*args, **kwargs):
        builds.append(True)
        pytest.fail("corner preamble refusal constructed a native problem")

    monkeypatch.setattr(model, "build_problem", forbidden_build)
    with pytest.raises(ValueError):
        model.run_model(parent.case, output, restart=parent.restart)
    assert builds == []
    assert sorted(path.name for path in output.iterdir()) == ["run-manifest.json"]
