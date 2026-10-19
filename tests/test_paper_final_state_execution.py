"""Reachable cold orchestration contracts with explicit non-native doubles."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from pathlib import Path

import pytest
from test_paper_final_state_admission import checked, sync, write
from test_paper_final_state_admission import contract as contract_fixture
from test_paper_final_state_admission import deny_native as guard_fixture

from runners import paper_final_state_qualification as action


@pytest.fixture
def contract(tmp_path, monkeypatch):
    return contract_fixture.__wrapped__(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def deny_native(monkeypatch):
    yield from guard_fixture.__wrapped__(monkeypatch)


def admission(f):
    reservation = write(f.policy_path.with_name("root-reservation.json"), {
        "schema": action.SCHEMA + "/root-reservation", "policy": f.policy_record,
        "whole_allowance_reserved": True, "caps": dict.fromkeys(action.CAPS, 50),
        "prior_expenditure": {"synthetic": True}, "historical_totals": {"actual_updates": None},
        "not_after_utc": f.policy["not_after_utc"]})
    return write(f.policy_path.with_name("admission.json"), {
        "schema": action.SCHEMA + "/admission", "policy": f.policy_record,
        "reservation": reservation, "not_after_utc": f.policy["not_after_utc"]})


class FakeProblem:
    def initialise(self):
        pass

    def load_state(self, *args, **kwargs):
        pass

    def save_state(self, *args, **kwargs):
        pass

    def get_residuals(self):
        pass

    def _snapshot_state(self):
        self.save_state()

    def _restore_state(self):
        self.load_state()

    def actions_before_stationary_solve(self, **kwargs):
        pass

    actions_before_transient_solve = actions_before_stationary_solve

    def solve(self):
        pytest.fail("solve escaped the guard")

    force_remesh = solve
    run = solve
    solve_eigenproblem = solve
    steady_newton_solve = solve
    shift_time_values = solve
    adapt = solve


class Backend:
    def __init__(self, fault=None):
        self.fault, self.calls = fault, []

    @contextmanager
    def session(self, d, output, budget):
        with action.lifecycle_guards(FakeProblem, budget):
            budget.debit("construct")
            self.calls.append("construct")
            p = FakeProblem()
            p.initialise()
            if self.fault == "initialise_solve":
                p.solve()
            if self.fault == "caught_solve":
                try:
                    p.solve()
                except ValueError:
                    pass
            yield p
            if self.fault == "cleanup":
                raise RuntimeError("synthetic cleanup failure")

    def load(self, p, d, output):
        self.calls.append("load")
        p.load_state()
        if self.fault == "load":
            raise RuntimeError("synthetic load failure")
        if self.fault == "remesh":
            p.force_remesh()

    def signature(self, p, d):
        p._snapshot_state()
        self.calls.append("signature")
        value = copy.deepcopy(d["restart"]["roundtrip"]["after"])
        if self.fault == "signature" and self.calls.count("signature") > 1:
            value["time"] += 1
        if self.fault == "wrong_loaded_parent":
            value["time"] += 1
        if self.fault == "loaded_history":
            value["serialized_state"]["payload_sha256"] = "0" * 64
        return value

    def measures(self, p, d):
        self.calls.append("measure")
        p.get_residuals()
        values = copy.deepcopy(action.read_bound(d["policy"]["summary"]))
        values["frame_speed"] = d["producer_scalars"]["frame_speed"]
        if self.fault == "producer_scalar":
            values["lower_flux"] += 1e-12
        if self.fault == "gate":
            values["lower_pressure_rms"] = 1.0
        if self.fault == "time":
            p.shift_time_values()
        if self.fault == "eigen":
            p.solve_eigenproblem()
        return values


def test_one_session_load_and_measure_no_solve(contract):
    f = contract
    d, backend = checked(f), Backend()
    before = action.tree_inventory(f.policy["parent_attempt_root"])
    result = action.execute(d, admission(f), backend=backend)
    assert result["native_qualified"] is True  # Software double result only.
    assert backend.calls == ["construct", "load", "signature", "measure", "measure", "signature"]
    assert result["lifecycle_debits"]["construct"] == 1
    assert result["lifecycle_debits"]["measure_calls"] == 2
    assert result["before"] == result["after"]
    assert action.tree_inventory(f.policy["parent_attempt_root"]) == before
    assert (Path(f.policy["output"]) / "run-manifest.json").is_file()
    with pytest.raises(ValueError):
        action.execute(d, admission(f), backend=backend)


@pytest.mark.parametrize("fault", ["initialise_solve", "load", "remesh", "gate", "signature",
                                   "time", "eigen", "cleanup", "caught_solve", "wrong_loaded_parent",
                                   "loaded_history"])
def test_failure_never_qualifies(contract, fault):
    f = contract
    with pytest.raises((ValueError, RuntimeError)):
        action.execute(checked(f), admission(f), backend=Backend(fault))
    out = Path(f.policy["output"])
    assert not (out / "final-qualification.json").exists()
    assert action.shared.read_object(out / "qualification-failure.json")["native_qualified"] is False


def test_whole_attempt_drift_refuses_before_construction(contract):
    f = contract
    d = checked(f)
    record = admission(f)
    (f.parent.parent / "late-history").write_text("synthetic drift")
    backend = Backend()
    with pytest.raises(ValueError, match="attempt changed"):
        action.execute(d, record, backend=backend)
    assert backend.calls == []


@pytest.mark.parametrize("fault", ["boolean", "policy", "reserved", "cap", "expired"])
def test_separate_admission_is_required(contract, fault):
    f = contract
    record = admission(f)
    data = action.read_bound(record)
    reservation_path = Path(data["reservation"]["path"])
    reservation = action.read_bound(data["reservation"])
    if fault == "boolean":
        record = True
    elif fault == "policy":
        data["policy"]["sha256"] = "0" * 64
    elif fault == "reserved":
        reservation["whole_allowance_reserved"] = False
    elif fault == "cap":
        reservation["caps"]["load_state"] = True
    elif fault == "expired":
        data["not_after_utc"] = "2000-01-01T00:00:00Z"
    if fault != "boolean":
        data["reservation"] = write(reservation_path, reservation)
        record = write(Path(record["path"]), data)
    with pytest.raises((ValueError, TypeError)):
        action.execute(checked(f), record, backend=Backend())
    assert not Path(f.policy["output"]).exists()


def test_before_call_debit_and_restoration_of_guards():
    class Budget:
        def __init__(self):
            self.calls = []

        def debit(self, name):
            self.calls.append(name)
            if name == "load_state":
                raise ValueError("allowance exhausted before entry")

    original = FakeProblem.solve
    original_attributes = dict(vars(FakeProblem))
    budget = Budget()
    with (pytest.raises(ValueError, match="intercepted"),
          action.lifecycle_guards(FakeProblem, budget)):
        with pytest.raises(ValueError, match="allowance exhausted"):
            FakeProblem().load_state()
        with pytest.raises(ValueError, match="numerical operation"):
            FakeProblem().solve()
        # The enclosing guard remembers even an intercepted and caught attempt.
        with pytest.raises(ValueError):
            FakeProblem().adapt()
        assert budget.calls == ["load_state"]
    assert FakeProblem.solve is original
    assert dict(vars(FakeProblem)) == original_attributes


def test_default_adapter_uses_exact_loader_without_remesh(contract, monkeypatch):
    f, backend = contract, action.NativeBackend()
    from runners import extract_paper_port as capture

    owned = {"state": {"path": "owned-state", "sha256": "1" * 64},
             "meshes": [{"path": "owned-mesh", "sha256": "2" * 64}],
             "mesh_exchange": {"mesh.fixture": "owned-mesh"}}
    monkeypatch.setattr(capture, "copy_owned_inputs", lambda d, out: copy.deepcopy(owned))
    observed = []
    monkeypatch.setattr(action.model, "_load_stationary_restart", lambda *args: observed.append(args))
    d = checked(f)
    backend.load("problem-double", d, Path(f.policy["output"]))
    assert len(observed) == 1
    problem, case, output, restart, az = observed[0]
    assert problem == "problem-double" and case == f.case and az is False
    assert restart["state"]["path"] == "owned-state"
    assert d["restart"]["state"]["path"] != "owned-state"
    assert restart["stage"] == d["restart"]["stage"]
    assert restart["roundtrip"] == d["restart"]["roundtrip"]
    assert output == Path(f.policy["output"])


def test_default_session_initialises_exactly_once_under_guards(contract, monkeypatch):
    from runners import extract_paper_port as capture

    calls = []
    class Problem(FakeProblem):
        def __enter__(self):
            calls.append("enter")
            return self

        def __exit__(self, *args):
            calls.append("exit")

        def set_output_directory(self, value):
            calls.append(("output", value))

        def set_linear_solver(self, value):
            calls.append(("solver", value))

        def set_c_compiler(self, value):
            calls.append(("compiler", value))

        def initialise(self):
            assert self.initial_adaption_steps == 0
            assert self.project_initial_conditions is False
            calls.append("initialise")

        def is_distributed(self):
            return False

    def build(case, *, initial_bond):
        assert case == contract.case
        assert initial_bond == contract.case["physics"]["bond"]
        calls.append("build")
        return Problem()

    class Budget:
        def debit(self, name):
            calls.append(("debit", name))

    monkeypatch.setattr(capture, "_native_runtime_api", lambda: (0, Problem))
    monkeypatch.setattr(action.model, "build_problem", build)
    output = Path(contract.policy["output"])
    with action.NativeBackend().session(checked(contract), output, Budget()) as problem:
        assert isinstance(problem, Problem)
    assert calls[0:2] == [("debit", "construct"), "build"]
    assert calls.count("initialise") == 1 and calls[-1] == "exit"
    assert ("debit", "initialise") in calls
    assert ("output", str(output / "solver")) in calls


@pytest.mark.parametrize("deadline", ["policy", "admission", "reservation"])
def test_expiry_mid_session_stops_before_next_native_boundary(contract, monkeypatch, deadline):
    from datetime import UTC, datetime
    f = contract
    if deadline == "policy":
        f.policy["not_after_utc"] = "2098-01-01T00:00:00Z"
        sync(f)
    record = admission(f)
    d = checked(f)
    admission_value = action.read_bound(record)
    reservation = action.read_bound(admission_value["reservation"])
    # Distinct immutable deadlines let each test identify the actual predicate.
    if deadline == "policy":
        # Keep admission and reservation later to distinguish the policy gate.
        reservation["not_after_utc"] = "2099-01-01T00:00:00Z"
        admission_value["not_after_utc"] = "2099-01-01T00:00:00Z"
        admission_value["reservation"] = write(Path(admission_value["reservation"]["path"]), reservation)
        record = write(Path(record["path"]), admission_value)
    elif deadline == "admission":
        admission_value["not_after_utc"] = "2098-01-01T00:00:00Z"
        record = write(Path(record["path"]), admission_value)
    else:
        reservation["not_after_utc"] = "2098-01-01T00:00:00Z"
        admission_value["reservation"] = write(Path(admission_value["reservation"]["path"]), reservation)
        record = write(Path(record["path"]), admission_value)
    output = Path(f.policy["output"])
    output.mkdir()
    budget = action.Budget(d, record, output)
    budget.debit("construct")
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2098, 6, 1, tzinfo=UTC)
    monkeypatch.setattr(action.shared, "datetime", Clock)
    with pytest.raises(ValueError, match="deadline expired"):
        budget.debit("initialise")
    assert budget.used["construct"] == 1 and budget.used["initialise"] == 0


def test_replay_after_runtime_deletion_is_refused(contract):
    import shutil
    f = contract
    d, record = checked(f), admission(f)
    action.execute(d, record, backend=Backend())
    shutil.rmtree(f.policy["output"])  # Synthetic fixture only.
    backend = Backend()
    with pytest.raises(ValueError, match="already claimed"):
        action.execute(d, record, backend=backend)
    assert backend.calls == []


def test_gate_passing_scalar_mismatch_refuses(contract):
    with pytest.raises(ValueError, match="bound producer scalars"):
        action.execute(checked(contract), admission(contract), backend=Backend("producer_scalar"))


@pytest.mark.parametrize("marker,floor", [("init", 1), ("stationary", 3), ("transient", 3)])
def test_stage_dependent_bc_floor(contract, marker, floor):
    d, record = checked(contract), admission(contract)
    d["restart"]["stage"]["bc_mode"] = marker
    data = action.read_bound(record)
    reservation = action.read_bound(data["reservation"])
    reservation["caps"]["bc_preparation"] = floor - 1
    data["reservation"] = write(Path(data["reservation"]["path"]), reservation)
    record = write(Path(record["path"]), data)
    with pytest.raises(ValueError, match="necessary call-site minima"):
        action.admission_for(record, d)


@pytest.mark.parametrize("when", ["before_load", "closeout"])
def test_mid_session_parent_drift(contract, when):
    class Drift(Backend):
        @contextmanager
        def session(self, d, output, budget):
            with super().session(d, output, budget) as p:
                if when == "before_load":
                    (contract.parent / "drift").write_text("synthetic")
                yield p
                if when == "closeout":
                    (contract.parent / "drift").write_text("synthetic")
    with pytest.raises(ValueError, match="parent attempt changed|producer attempt changed"):
        action.execute(checked(contract), admission(contract), backend=Drift())


@pytest.mark.parametrize("failure", ["progress", "publication"])
def test_partial_publication_keeps_spent_claim(contract, monkeypatch, failure):
    original = action.shared.exclusive
    if failure == "progress":
        def progress(*args, **kwargs):
            raise OSError("synthetic progress failure")
        monkeypatch.setattr(action.runner, "append_progress", progress)
    else:
        def exclusive(path, value):
            if Path(path).name == "final-qualification.json":
                raise OSError("synthetic publication failure")
            return original(path, value)
        monkeypatch.setattr(action.shared, "exclusive", exclusive)
    with pytest.raises(OSError, match="synthetic"):
        action.execute(checked(contract), admission(contract), backend=Backend())
    out = Path(contract.policy["output"])
    receipt = action.shared.read_object(out / "qualification-failure.json")
    assert receipt["whole_allowance_spent"] is True
    assert Path(receipt["spent_claim"]["path"]).parent == out.parent
