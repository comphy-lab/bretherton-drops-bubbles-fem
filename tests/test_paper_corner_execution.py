"""Mocked software contracts for transition ordering and failure propagation.

No problem, checkpoint or reported quantity in this file is native evidence.
All executor file I/O and native entry points are replaced.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from problems import paper_bubble as model
from runners import paper_corner_transition as transition
from runners import run_paper_case as runner

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "validation/herradaEtAl_paper_model/cases"
CHECK_NAMES = {
    "stationary", "lower_static_pressure", "flux", "volume", "volume_integrals",
}


@pytest.fixture
def execution(tmp_path, monkeypatch):
    original, target = (json.loads((CASES / name).read_text(encoding="utf-8")) for name in (
        "h15-bo1p56.json", "h15-bo1p56-corner-q4.json"))
    bond_index = 5
    bond = model.stationary_bond_schedule(original)[bond_index]
    output = tmp_path / "transition"
    parent = tmp_path / "parent"
    restart = {
        "stage": {"kind": "completed_polish", "bond_index": bond_index, "bond": bond,
                  "ca_in": original["physics"]["ca_in"], "bc_mode": "init"},
        "packet": {"path": str(parent / "checkpoints/bond_005/resume.json")},
        "parent_manifest": {"path": str(parent / "run-manifest.json")},
    }
    lineage = {"schema": transition.LINEAGE_SCHEMA, "bond_index": bond_index,
               "bond": bond, "active": True}
    declaration = {"schema": transition.LINEAGE_SCHEMA, "restart": restart, "lineage": lineage}
    manifest = {"corner_transition": copy.deepcopy(declaration),
                "corner_lineage": copy.deepcopy(lineage)}
    events, writes, progress, verifications = [], [], [], []
    controls = SimpleNamespace(fail_at=None, refuse_verification_at=None,
                               lose_refinement=False, remesh_budget=None, change_forcing=None,
                               remesh_result=True)
    failure = RuntimeError("synthetic transition failure")
    handle = SimpleNamespace(problem=None)
    volume = model.case_geometry(original).volume
    measures = {
        "stationary_residual_linf": 1e-9, "lower_pressure_rms": 5e-7,
        "lower_flux": 0.01, "upper_flux": 0.01, "flux_absolute_error": 0.0,
        "gas_volume": volume, "surface_volume": volume, "volume_relative_error": 0.0,
        "volume_integral_relative_error": 0.0, "checks": dict.fromkeys(CHECK_NAMES, True),
    }
    polish_result = {"kind": "synthetic_original_polish", "stationary": True}
    checkpoint_result = {"bond_index": bond_index, "bond": bond,
                         "resume_packet": "checkpoints/bond_005/resume.json"}

    def step(name):
        events.append(name)
        if controls.fail_at == name:
            raise failure

    class ProblemDouble:
        def __init__(self):
            self.phase = "created"
            self.corner_refinement_active = False
            self.corner_remesh_attempts = 0
            self.closed = False
            self.exit_error = None
            self.parameters = {"Bo": SimpleNamespace(value=bond),
                               "Ca_in": SimpleNamespace(value=target["physics"]["ca_in"])}
            self._paper_mesh_template = SimpleNamespace(_get_template=lambda: self)

        def __enter__(self):
            return self

        def __exit__(self, kind, error, traceback):
            self.closed = True
            self.exit_error = error
            return False

        def set_output_directory(self, value):
            assert Path(value) == output / "solver"

        def set_linear_solver(self, value):
            pass

        def set_c_compiler(self, value):
            pass

        def initialise(self):
            assert self.corner_refinement_active is False
            step("initialise_disabled")
            self.phase = "initialised"

        def activate_corner_refinement(self):
            assert self.phase == "parent_checked"
            assert self.corner_refinement_active is False
            step("activate")
            self.corner_refinement_active = True
            self.phase = "active"

        def force_remesh(self):
            assert self.phase == "active"
            assert self.corner_refinement_active is True
            self.corner_remesh_attempts += 1
            step("remesh")
            self.phase = "remeshed"
            return controls.remesh_result

        def get_global_parameter(self, name):
            return self.parameters[name]

    def build(case, *, initial_bond, corner_refinement_active):
        assert case is target
        assert initial_bond == bond
        assert corner_refinement_active is False
        step("build_disabled")
        handle.problem = ProblemDouble()
        return handle.problem

    def verify(declared, case):
        assert declared is declaration
        assert case is target
        phase = "before_build" if handle.problem is None else handle.problem.phase
        verifications.append(phase)
        if controls.refuse_verification_at == phase:
            raise failure
        return original

    def load(problem, case, destination, packet, azimuthal_stability):
        assert problem.phase == "initialised"
        assert problem.corner_refinement_active is False
        assert case is original
        assert destination == output
        assert packet is restart
        assert azimuthal_stability is False
        step("load_parent")
        problem.phase = "loaded"

    def native_measures(problem, case):
        expected = {
            "loaded": ("parent_checks", original, "parent_checked"),
            "polished": ("target_checks", target, "target_checked"),
            "restored": ("restored_checks", target, "restored_checked"),
        }
        event, expected_case, next_phase = expected[problem.phase]
        assert case is expected_case
        if event == "parent_checks":
            assert problem.corner_refinement_active is False
        step(event)
        problem.phase = next_phase
        return copy.deepcopy(measures)

    def polish(problem, case, destination, label, *, initial_relaxation):
        assert problem.phase == "remeshed"
        assert problem.corner_refinement_active is True
        assert case is target
        assert destination == output
        # Preserve the original full-polish entry point and its initial damping.
        assert initial_relaxation == 1.0
        step("original_polish")
        problem.phase = "polished"
        if controls.remesh_budget is not None:
            problem.corner_remesh_attempts = controls.remesh_budget
        if controls.change_forcing is not None:
            problem.parameters[controls.change_forcing].value += 0.01
        return polish_result

    def checkpoint(problem, case, destination, index, azimuthal_stability):
        assert problem.phase == "target_checked"
        assert problem.corner_refinement_active is True
        assert case is target
        assert destination == output
        assert index == bond_index
        assert azimuthal_stability is False
        step("checkpoint_restore")
        problem.phase = "restored"
        if controls.lose_refinement:
            problem.corner_refinement_active = False
        return checkpoint_result

    def read_json(path):
        assert Path(path) == output / "run-manifest.json"
        return copy.deepcopy(manifest)

    def write_json(path, value):
        writes.append((Path(path), copy.deepcopy(value)))

    def append_progress(destination, value):
        assert destination == output
        event = value["event"]
        step({"corner_transition_remesh_requested": "remesh_requested",
              "corner_transition_qualified": "qualified_progress"}[event])
        progress.append(copy.deepcopy(value))

    monkeypatch.setattr(model, "build_problem", build)
    monkeypatch.setattr(model, "_load_stationary_restart", load)
    monkeypatch.setattr(model, "_checkpoint_stationary_state", checkpoint)
    monkeypatch.setattr(model, "polish_confined_state", polish)
    monkeypatch.setattr(transition, "_native_measures", native_measures)
    monkeypatch.setattr(transition, "verify_transition", verify)
    monkeypatch.setattr(transition, "_portable_mesh_evidence", lambda *args: {"software_fixture": True})
    monkeypatch.setattr(runner, "_read_json", read_json)
    monkeypatch.setattr(runner, "_exclusive_json", write_json)
    monkeypatch.setattr(runner, "append_progress", append_progress)
    return SimpleNamespace(
        original=original, case=target, output=output, declaration=declaration,
        manifest=manifest, restart=restart, lineage=lineage, controls=controls,
        failure=failure, handle=handle, events=events, writes=writes, progress=progress,
        verifications=verifications, measures=measures, polish_result=polish_result,
        checkpoint_result=checkpoint_result)


def execute(fixture):
    return transition.execute_transition(fixture.case, fixture.output, fixture.declaration)


def qualified_events(fixture):
    return [row for row in fixture.progress if row["event"] == "corner_transition_qualified"]


def work_receipts(fixture):
    return [value for path, value in fixture.writes if path.name == "corner-transition-work.json"]


def test_transition_orders_qualification_activation_and_portable_round_trip(execution):
    result = execute(execution)
    assert execution.events == [
        "build_disabled", "initialise_disabled", "load_parent", "parent_checks",
        "activate", "remesh_requested", "remesh", "original_polish", "target_checks",
        "checkpoint_restore", "restored_checks", "qualified_progress",
    ]
    assert execution.handle.problem.closed is True
    assert execution.handle.problem.exit_error is None
    assert execution.handle.problem.corner_remesh_attempts == 1
    assert (execution.output / "transition-parent-checks.json", execution.measures) in execution.writes
    assert work_receipts(execution) == [{
        "status": "qualified", "bond_index": execution.restart["stage"]["bond_index"],
        "bond": execution.restart["stage"]["bond"], "remesh_attempts": 1,
        "explicit_remesh_returned": True, "mesh_generation": {"software_fixture": True},
    }]
    assert [row["event"] for row in execution.progress] == [
        "corner_transition_remesh_requested", "corner_transition_qualified",
    ]
    assert qualified_events(execution)[0]["checks"] == dict.fromkeys(CHECK_NAMES, True)
    assert result["status"] == "phase_completed"
    assert result["scientific_status"] == "phase_checks_passed"
    assert result["completion_reached"] is False
    assert result["phase_completion_reached"] is True
    assert result["corner_refinement_active"] is True
    assert result["corner_lineage"] == execution.lineage
    assert result["checks"] == dict.fromkeys(CHECK_NAMES, True)
    assert result["bond"] == execution.restart["stage"]["bond"]
    assert result["ca_in"] == execution.case["physics"]["ca_in"]
    assert result["stationary_phase"]["verified_checkpoint"] == execution.checkpoint_result
    assert execution.polish_result in result["route"]


@pytest.mark.parametrize("field", ["corner_transition", "corner_lineage"])
@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_manifest_refusal_precedes_problem_construction(execution, field, damage):
    if damage == "missing":
        del execution.manifest[field]
    else:
        execution.manifest[field] = {"unbound": True}
    with pytest.raises(ValueError):
        execute(execution)
    assert execution.handle.problem is None
    assert execution.events == []
    assert execution.verifications == []
    assert execution.writes == []
    assert execution.progress == []


@pytest.mark.parametrize("phase,forbidden_next", [
    ("before_build", "build_disabled"),
    ("initialised", "load_parent"),
    ("parent_checked", "activate"),
])
def test_input_revalidation_refusal_stops_before_its_next_native_boundary(
        execution, phase, forbidden_next):
    execution.controls.refuse_verification_at = phase
    with pytest.raises(RuntimeError) as raised:
        execute(execution)
    assert raised.value is execution.failure
    assert forbidden_next not in execution.events
    assert "checkpoint_restore" not in execution.events
    assert execution.progress == []
    if execution.handle.problem is not None:
        assert execution.handle.problem.closed is True
        assert execution.handle.problem.exit_error is execution.failure


@pytest.mark.parametrize("failed_gate", ["parent_checks", "target_checks"])
def test_failed_pre_or_post_transition_checks_never_checkpoint(execution, failed_gate):
    execution.controls.fail_at = failed_gate
    with pytest.raises(RuntimeError) as raised:
        execute(execution)
    assert raised.value is execution.failure
    assert "checkpoint_restore" not in execution.events
    assert "restored_checks" not in execution.events
    assert qualified_events(execution) == []
    assert execution.handle.problem.closed is True
    assert execution.handle.problem.exit_error is execution.failure
    if failed_gate == "parent_checks":
        assert execution.handle.problem.corner_refinement_active is False
        assert "activate" not in execution.events
        assert "remesh" not in execution.events
        assert "original_polish" not in execution.events
        assert execution.writes == []
        assert execution.progress == []
    else:
        assert "original_polish" in execution.events
        assert [row["event"] for row in execution.progress] == ["corner_transition_remesh_requested"]
        assert work_receipts(execution) == [{
            "status": "incomplete", "bond_index": execution.restart["stage"]["bond_index"],
            "bond": execution.restart["stage"]["bond"], "remesh_attempts": 1,
            "explicit_remesh_returned": True,
        }]


def test_failed_target_retains_finite_measures_before_refusal(execution, monkeypatch):
    actual = transition._native_measures

    def failed_target(problem, case):
        values = actual(problem, case)
        if case is execution.case:
            values["lower_pressure_rms"] = 1.2e-6
            values["checks"]["lower_static_pressure"] = False
        return values

    monkeypatch.setattr(transition, "_native_measures", failed_target)
    with pytest.raises(ValueError, match="refined target failed numerical"):
        execute(execution)
    record = next(value for path, value in execution.writes if path.name == "transition-target-checks.json")
    assert record["lower_pressure_rms"] == 1.2e-6
    assert record["checks"]["lower_static_pressure"] is False
    assert "checkpoint_restore" not in execution.events
    assert execution.handle.problem._corner_transition_active is False
    assert not qualified_events(execution)


@pytest.mark.parametrize("result", [False, None, 1])
def test_transition_refuses_nontrue_native_remesh_result(execution, result):
    execution.controls.remesh_result = result
    with pytest.raises(ValueError, match="did not regenerate"):
        execute(execution)
    assert "original_polish" not in execution.events
    assert "checkpoint_restore" not in execution.events
    assert execution.handle.problem.corner_remesh_attempts == 1
    assert execution.handle.problem._corner_transition_active is False


@pytest.mark.parametrize("failed_step,forbidden_later", [
    ("build_disabled", "initialise_disabled"),
    ("initialise_disabled", "load_parent"),
    ("load_parent", "parent_checks"),
    ("activate", "remesh"),
    ("remesh", "original_polish"),
    ("original_polish", "target_checks"),
    ("checkpoint_restore", "restored_checks"),
    ("restored_checks", "qualified_progress"),
])
def test_failure_propagates_without_executing_later_transition_steps(
        execution, failed_step, forbidden_later):
    execution.controls.fail_at = failed_step
    with pytest.raises(RuntimeError) as raised:
        execute(execution)
    assert raised.value is execution.failure
    assert forbidden_later not in execution.events
    assert qualified_events(execution) == []
    if execution.handle.problem is not None:
        assert execution.handle.problem.closed is True
        assert execution.handle.problem.exit_error is execution.failure


@pytest.mark.parametrize("parameter", ["Bo", "Ca_in"])
def test_polish_cannot_change_forcing_before_qualification_and_checkpoint(execution, parameter):
    execution.controls.change_forcing = parameter
    with pytest.raises(ValueError):
        execute(execution)
    assert "target_checks" not in execution.events
    assert "checkpoint_restore" not in execution.events
    assert qualified_events(execution) == []
    assert execution.handle.problem.closed is True


def test_polish_cannot_exceed_the_existing_three_remesh_allowance(execution):
    execution.controls.remesh_budget = 4
    with pytest.raises(ValueError):
        execute(execution)
    assert "target_checks" not in execution.events
    assert "checkpoint_restore" not in execution.events
    assert qualified_events(execution) == []
    assert work_receipts(execution)[0]["remesh_attempts"] == 4
    assert work_receipts(execution)[0]["status"] == "incomplete"


def test_restored_checkpoint_must_retain_active_corner_grading(execution):
    execution.controls.lose_refinement = True
    with pytest.raises(ValueError):
        execute(execution)
    assert "checkpoint_restore" in execution.events
    assert "restored_checks" in execution.events
    assert qualified_events(execution) == []
    assert execution.handle.problem.closed is True
