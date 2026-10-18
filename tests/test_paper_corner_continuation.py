"""Mocked software contracts for continuing an admitted corner-mesh parent.

Canonical parent JSON is genuinely digest checked. Solver calls, observables
and state transfer are synthetic; these tests provide no native evidence.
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

ROOT = Path(__file__).resolve().parents[1]
CASE_PATH = ROOT / "validation/herradaEtAl_paper_model/cases/h15-bo1p56-corner-q4.json"
CHECK_NAMES = {"stationary", "lower_static_pressure", "flux", "volume", "volume_integrals"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


@pytest.fixture
def continuation(tmp_path, monkeypatch):
    case = json.loads(CASE_PATH.read_text(encoding="utf-8"))
    case_sha256 = digest(CASE_PATH)
    schedule = model.stationary_bond_schedule(case)
    geometry = model.case_geometry(case)
    parent = tmp_path / "parent"
    parent.mkdir()
    output = tmp_path / "child"
    output.mkdir()
    parent_manifest = parent / "run-manifest.json"
    parent_summary = parent / "summary.json"
    packet = parent / "checkpoints/bond_005/resume.json"
    lineage = {"schema": transition.LINEAGE_SCHEMA, "target_case_sha256": case_sha256,
               "original_case_sha256": "1" * 64, "active": True,
               "bond_index": 5, "bond": schedule[5]}
    write_json(parent_manifest, {"corner_lineage": copy.deepcopy(lineage)})
    restart = {
        "stage": {"kind": "completed_polish", "bond_index": 5, "bond": schedule[5],
                  "ca_in": case["physics"]["ca_in"], "bc_mode": "init"},
        "parent_manifest": {"path": str(parent_manifest), "sha256": digest(parent_manifest)},
        "packet": {"path": str(packet)},
        "state": {"path": str(packet.with_name("state.dump")), "sha256": "a" * 64},
    }
    summary = {
        "status": "phase_completed", "scientific_status": "phase_checks_passed",
        "completion_reached": False, "phase_completion_reached": True,
        "problem": "finite_gas_bubble", "azimuthal_stability": False,
        "ca_in": case["physics"]["ca_in"], "bond": schedule[5],
        "stationary_residual_linf": 1e-9, "lower_pressure_rms": 5e-7,
        "lower_flux": 0.01, "upper_flux": 0.01, "flux_absolute_error": 0.0,
        "gas_volume": geometry.volume, "surface_volume": geometry.volume,
        "volume_relative_error": 0.0, "checks": dict.fromkeys(CHECK_NAMES, True),
        "corner_lineage": copy.deepcopy(lineage), "corner_refinement_active": True,
        "stationary_phase": {
            "stop_after_bond_index": 5, "attained_bond": schedule[5],
            "case_target_bond": case["physics"]["bond"], "case_target_reached": False,
            "verified_checkpoint": {"bond_index": 5, "bond": schedule[5],
                                    "resume_packet": "checkpoints/bond_005/resume.json"},
        },
    }
    write_json(parent_summary, summary)
    write_json(output / "run-manifest.json", {
        "case_sha256": case_sha256, "qualified_parent_summary_sha256": digest(parent_summary),
        "restart": copy.deepcopy(restart), "corner_lineage": copy.deepcopy(lineage),
    })
    events, polishes, checkpoints, copies = [], [], [], []
    controls = SimpleNamespace(lose_grading=False, change_summary_on_initialise=False)
    handle = SimpleNamespace(problem=None)
    original_read_bound_json = transition._read_bound_json

    def observe_bound_json(record):
        path = Path(record["path"])
        if path == parent_manifest:
            events.append("read_bound_parent_manifest")
        elif path == parent_summary:
            events.append("read_bound_parent_summary")
        return original_read_bound_json(record)

    class ProblemDouble:
        def __init__(self):
            self.geometry = geometry
            self.parameters = {
                "Ca_in": SimpleNamespace(value=case["physics"]["ca_in"]),
                "Bo": SimpleNamespace(value=case["solve"]["initial_bond"]),
            }
            self.corner_refinement_active = True
            self.corner_remesh_attempts = 0
            self._paper_mesh_template = SimpleNamespace(_get_template=lambda: self)
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True
            return False

        def set_output_directory(self, path):
            assert Path(path) == output / "solver"

        def set_linear_solver(self, value):
            pass

        def set_c_compiler(self, value):
            pass

        def initialise(self):
            events.append("initialise")
            if controls.change_summary_on_initialise:
                # Keep valid JSON while changing the exact bound bytes.
                parent_summary.write_bytes(parent_summary.read_bytes() + b" ")

        def setup_for_stability_analysis(self, **kwargs):
            pytest.fail("non-AZ continuation configured azimuthal fields")

        def run(self, *args, **kwargs):
            pytest.fail("completed parent replayed a transient seed")

        def activate_corner_refinement(self):
            pytest.fail("admitted continuation replayed transition activation")

        def force_remesh(self):
            pytest.fail("admitted continuation replayed the transition remesh")

        def get_global_parameter(self, name):
            return self.parameters[name]

        def observable(self, name, domain="liquid"):
            if name in {"volume", "surface_volume"}:
                return geometry.volume if domain == "gas" or name == "surface_volume" else 1.0
            if name == "area":
                return 1.0
            if name == "pressure_squared":
                return (5e-7) ** 2
            if name == "flux":
                return 0.01
            if name in {"velocity_squared", "pressure"}:
                return 0.0
            pytest.fail(f"unexpected observable in continuation fixture: {name}")

        def frame_speed(self):
            return 0.01

        def get_ode(self, domain):
            return SimpleNamespace(get_value=lambda *args, **kwargs: 0.0)

        def interface_polyline(self):
            return [0.0, 1.0, 2.0], [0.0, 0.5, 0.0]

        def save_state(self, path, **kwargs):
            assert Path(path) == output / "solver/phase_final.dump"
            events.append("save_state")

    def build(same_case, *, initial_bond):
        assert same_case == case
        assert initial_bond == case["solve"]["initial_bond"]
        assert events == ["read_bound_parent_manifest", "read_bound_parent_summary"]
        events.append("build")
        handle.problem = ProblemDouble()
        return handle.problem

    def load(problem, same_case, destination, selected, azimuthal_stability):
        assert same_case == case
        assert destination == output
        assert selected is restart
        assert azimuthal_stability is False
        assert events[-2:] == ["read_bound_parent_manifest", "read_bound_parent_summary"]
        events.append("load")
        problem.parameters["Bo"].value = restart["stage"]["bond"]
        problem.corner_refinement_active = not controls.lose_grading

    def polish(problem, same_case, destination, label, *, initial_relaxation):
        assert same_case == case
        assert destination == output
        assert problem.corner_refinement_active is True
        assert problem.parameters["Bo"].value == schedule[6]
        assert initial_relaxation == 1.0
        assert label not in {"seed", "corner_transition"}
        assert not label.startswith("resume_")
        events.append("polish")
        polishes.append((problem.parameters["Bo"].value, initial_relaxation))
        return {"kind": "synthetic_original_polish", "bond": schedule[6]}

    def checkpoint(problem, same_case, destination, index, azimuthal_stability):
        assert same_case == case
        assert destination == output
        assert azimuthal_stability is False
        assert problem.corner_refinement_active is True
        assert problem.parameters["Bo"].value == schedule[index]
        events.append("checkpoint")
        checkpoints.append(index)
        return {"bond_index": index, "bond": schedule[index],
                "resume_packet": f"checkpoints/bond_{index:03d}/resume.json"}

    def residual(problem):
        events.append("stationary_residual")
        return 1e-9

    def copy_state_file(source, destination, *, copy_mesh_files):
        assert Path(source) == output / "solver/phase_final.dump"
        assert Path(destination) == output / "checkpoints/phase_final.dump"
        assert copy_mesh_files is True
        events.append("copy_state")
        copies.append((source, destination))

    for name in ("pyoomph", "pyoomph.output", "pyoomph.output.states"):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys.modules["pyoomph.output.states"], "copy_state_file", copy_state_file,
                        raising=False)
    monkeypatch.setattr(transition, "_read_bound_json", observe_bound_json)
    monkeypatch.setattr(model, "build_problem", build)
    monkeypatch.setattr(model, "_load_stationary_restart", load)
    monkeypatch.setattr(model, "polish_confined_state", polish)
    monkeypatch.setattr(model, "_checkpoint_stationary_state", checkpoint)
    monkeypatch.setattr(model, "_stationary_residual", residual)
    return SimpleNamespace(case=case, output=output, restart=restart, lineage=lineage,
                           schedule=schedule, controls=controls, events=events,
                           polishes=polishes, checkpoints=checkpoints, copies=copies,
                           handle=handle)


def execute(fixture):
    return model.run_model(fixture.case, fixture.output, azimuthal_stability=False,
                           restart=fixture.restart, stop_after_bond_index=6)


def test_qualified_corner_parent_advances_one_original_polish_without_transition_replay(continuation):
    fixture = continuation
    summary = execute(fixture)
    assert fixture.events[:7] == [
        "read_bound_parent_manifest", "read_bound_parent_summary", "build", "initialise",
        "read_bound_parent_manifest", "read_bound_parent_summary", "load",
    ]
    assert fixture.polishes == [(fixture.schedule[6], 1.0)]
    assert fixture.checkpoints == [6]
    assert len(fixture.copies) == 1
    assert fixture.handle.problem.closed is True
    assert summary["bond"] == fixture.schedule[6]
    assert summary["ca_in"] == fixture.case["physics"]["ca_in"]
    assert summary["azimuthal_stability"] is False
    assert summary["status"] == "phase_completed"
    assert summary["scientific_status"] == "phase_checks_passed"
    assert summary["completion_reached"] is False
    assert summary["phase_completion_reached"] is True
    assert summary["checks"] == dict.fromkeys(CHECK_NAMES, True)
    assert summary["corner_lineage"] == fixture.lineage
    assert summary["corner_refinement_active"] is True
    assert summary["corner_remesh_attempts"] == 0
    assert summary["checkpoint"] == "checkpoints/phase_final.dump"
    assert summary["stationary_phase"]["verified_checkpoint"]["bond_index"] == 6
    assert summary["stationary_phase"]["case_target_reached"] is False


def test_loaded_parent_that_loses_corner_grading_refuses_before_polish(continuation):
    fixture = continuation
    fixture.controls.lose_grading = True
    with pytest.raises(ValueError):
        execute(fixture)
    assert "load" in fixture.events
    assert fixture.polishes == []
    assert fixture.checkpoints == []
    assert fixture.copies == []
    assert "stationary_residual" not in fixture.events
    assert fixture.handle.problem.closed is True


def test_summary_changed_after_initialise_refuses_before_loading_parent(continuation):
    fixture = continuation
    fixture.controls.change_summary_on_initialise = True
    with pytest.raises(ValueError):
        execute(fixture)
    assert fixture.events == [
        "read_bound_parent_manifest", "read_bound_parent_summary", "build", "initialise",
        "read_bound_parent_manifest", "read_bound_parent_summary",
    ]
    assert "load" not in fixture.events
    assert fixture.polishes == []
    assert fixture.checkpoints == []
    assert fixture.copies == []
    assert fixture.handle.problem.closed is True
