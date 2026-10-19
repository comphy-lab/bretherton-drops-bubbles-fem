"""Guarded software execution through injected project/problem doubles only."""

from __future__ import annotations

import copy
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from test_paper_same_bond_admission import checked, fresh_standard_attempt, record, sync, write
from test_paper_same_bond_admission import contract as contract_fixture
from test_paper_same_bond_admission import deny_native as native_fixture

from runners import paper_same_bond_remesh as action


@pytest.fixture
def contract(tmp_path, monkeypatch):
    return contract_fixture.__wrapped__(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def deny_native(monkeypatch):
    yield from native_fixture.__wrapped__(monkeypatch)


class FakeProblem:
    def __init__(self, before=None):
        self.before = before or (lambda operation: None)
        self.calls = []
        self.max_newton_iterations = 7
        self.remesh_result = True
        self.raise_remesh = False

    def initialise(self):
        self.before("initialise")
        self.calls.append("initialise")

    def load_state(self, *args, **kwargs):
        self.before("load_state")
        self.calls.append("load_state")

    def save_state(self, *args, **kwargs):
        self.before("save_state")
        self.calls.append("save_state")

    def get_residuals(self):
        self.before("get_residuals")
        self.calls.append("get_residuals")
        return 0.0

    def _snapshot_state(self):
        self.before("snapshot")
        self.calls.append("snapshot")
        return b"software"

    def _restore_state(self, *args):
        self.before("restore")
        self.calls.append("restore")

    def force_remesh(self):
        self.before("remesh_attempts")
        self.calls.append("remesh")
        if self.raise_remesh:
            raise RuntimeError("synthetic remesh failure")
        return self.remesh_result


class FakeBackend:
    def __init__(self, f, *, fail=None):
        self.f, self.fail = f, fail
        self.calls = []
        self.budget = None

    @contextmanager
    def session(self, d, directory, budget):
        self.budget = budget
        budget.debit("construct")
        phase = {"polish": False, "explicit_remesh": False, "callbacks": 0, "budget": budget}

        def before(operation):
            assert budget.used[operation] > 0, "native-like call reached before its durable debit"

        problem = FakeProblem(before)
        originals = action.install_call_guards(problem, phase, budget)
        problem.initialise()
        self.calls.append(("session", directory.name, copy.deepcopy(d["restart"]["stage"])))
        try:
            yield problem, phase
        finally:
            for name, value in originals.items():
                setattr(problem, name, value)

    def load(self, handle, d, output):
        handle[0].load_state("synthetic")
        assert d["restart"]["stage"]["kind"] == "completed_polish"
        self.calls.append(("load", d["restart"]["stage"]["bond_index"]))
        if self.fail == "load":
            raise RuntimeError("synthetic load refusal")

    def measures(self, handle, d):
        handle[1]["budget"].debit("measure_calls")
        handle[0].get_residuals()
        if self.fail == "parent_gate":
            raise action.Refusal("synthetic failing parent")
        keys = [
            "stationary_residual_linf",
            "lower_pressure_rms",
            "lower_flux",
            "upper_flux",
            "flux_absolute_error",
            "gas_volume",
            "surface_volume",
            "volume_relative_error",
            "volume_integral_relative_error",
            "checks",
        ]
        values = {key: copy.deepcopy(self.f.summary[key]) for key in keys}
        values.update(
            frame_speed=0.03,
            interface_solver_r_z=[[0.0, 1.0], [0.5, 2.0], [0.0, 3.0]],
            physical_gas_mean_pressure=2.0,
            gas_volume_target=values["gas_volume"],
            gas_pressure_multiplier_is_physical_mean=False,
        )
        if self.fail == "cold" and len([call for call in self.calls if call[0] == "session"]) == 2:
            values["frame_speed"] += 0.01
        return values

    def remesh(self, handle, d):
        problem, phase = handle
        phase["explicit_remesh"] = True
        problem.raise_remesh = self.fail == "remesh_exception"
        problem.remesh_result = self.fail != "remesh_noop"
        try:
            if problem.force_remesh() is not True:
                raise action.Refusal("synthetic no-op remesh")
        finally:
            phase["explicit_remesh"] = False
        self.calls.append(("remesh", d["restart"]["stage"]["bond"]))

    def polish(self, handle, d):
        problem, phase = handle
        phase["polish"] = True
        problem.max_newton_iterations = d["grant"]["remaining_new_allowances"]["newton_allowance"]
        accounting = action.NativeEntryAccounting(problem, phase, phase["budget"])
        try:
            accounting.before_newton()
            self.calls.append(("solve", d["restart"]["stage"]["bond"]))
            if self.fail == "solve_exception":
                raise RuntimeError("synthetic native failure after debit")
            if self.fail == "hidden_retry":
                accounting.before_newton()
            if self.fail == "auto_remesh":
                problem.force_remesh()
            # Deliberately zero callbacks: the full allowance must remain spent.
        finally:
            phase["polish"] = False
        return {
            "step_callbacks_observed": phase["callbacks"],
            "actual_updates": None,
            "actual_update_status": "UNOBSERVED",
        }

    def checkpoint(self, handle, d, output, budget):
        budget.debit("checkpoint_calls")
        handle[0].save_state()
        handle[0]._snapshot_state()
        handle[0]._restore_state(b"software")
        handle[0].get_residuals()
        if self.fail == "checkpoint":
            raise action.Refusal("synthetic restoration failure")
        folder = output / "checkpoints/bond_010"
        folder.mkdir(parents=True)
        state, mesh = folder / "state.fixture", folder / "mesh.fixture"
        state.write_text("new synthetic state")
        mesh.write_text("new synthetic remesh")
        packet = copy.deepcopy(self.f.packet)
        packet["parent_manifest"] = record(output / "run-manifest.json")
        packet["state"] = {**record(state), "format": "portable_file"}
        packet["meshes"] = [{**record(mesh), "stored_path": "mesh.fixture"}]
        packet["mesh_exchange"] = {"mesh.fixture": str(mesh)}
        packet["stage"]["bc_mode"] = "stationary"
        if self.fail == "advance":
            packet["stage"]["bond_index"] += 1
        write(folder / "resume.json", packet)
        return {
            "bond_index": 10,
            "bond": d["restart"]["stage"]["bond"],
            "resume_packet": "checkpoints/bond_010/resume.json",
        }


def admission(f):
    evidence = write(
        f.policy_path.with_name("operational.fixture.json"),
        {"synthetic": True, "no_native_authentication": True},
    )
    return write(
        f.policy_path.with_name("admission.json"),
        {
            "schema": action.SCHEMA + "/admission",
            "policy": f.policy_record,
            "action_id": f.policy["action_id"],
            "output": f.policy["output"],
            "not_after_utc": f.policy["not_after_utc"],
            "operational_evidence": [evidence],
        },
    )


def test_new_action_same_actual_stage_preserves_parent_and_emits_consumable_summary(contract):
    f = contract
    before = {str(p): p.read_bytes() for p in f.parent.rglob("*") if p.is_file()}
    backend = FakeBackend(f)
    result = action.execute(checked(f), admission(f), backend=backend)
    assert result["phase_completion_reached"] is True and result["completion_reached"] is False
    assert result["bond"] == f.packet["stage"]["bond"] != f.case["physics"]["bond"]
    assert result["fresh_cold_verified"] is True
    assert result["operational_qualification"] == "EXTERNAL_ROOT_REQUIRED"
    assert result["debits"]["reserved_before_calls"]["remesh_attempts"] == 1
    assert result["debits"]["reserved_before_calls"]["newton_allowance"] == 7
    assert result["debits"]["actual_updates"] is None
    assert result["polish"]["step_callbacks_observed"] == 0
    assert result["remesh"]["internal_linear_or_projection_counts"] is None
    assert before == {str(p): p.read_bytes() for p in f.parent.rglob("*") if p.is_file()}
    output = Path(f.policy["output"])
    packet = action.runner.validate_restart(
        output / "checkpoints/bond_010/resume.json",
        f.case,
        f.policy["case"]["sha256"],
        component=f.component,
        environment=f.environment,
        azimuthal_stability=False,
    )
    assert (
        action.corner.validate_variant_parent(
            packet, f.case, f.policy["case"]["sha256"], action.digest(output / "summary.json")
        )
        == f.manifest["corner_lineage"]
    )
    assert [call[0] for call in backend.calls].count("solve") == 1


@pytest.mark.parametrize(
    "failure",
    [
        "load",
        "parent_gate",
        "remesh_exception",
        "remesh_noop",
        "solve_exception",
        "hidden_retry",
        "auto_remesh",
        "checkpoint",
        "advance",
        "cold",
    ],
)
def test_failure_never_refunds_or_qualifies_or_replays(contract, failure):
    f = contract
    d = checked(f)
    backend = FakeBackend(f, fail=failure)
    with pytest.raises((ValueError, RuntimeError)):
        action.execute(d, admission(f), backend=backend)
    summary = action.read_object(Path(f.policy["output"]) / "summary.json")
    assert summary["scientific_status"] == "unqualified"
    assert summary["phase_completion_reached"] is False
    assert summary["debits"]["whole_grant_spent"] is True
    assert summary["debits"]["actual_updates"] is None
    if failure not in {"load", "parent_gate"}:
        assert summary["debits"]["reserved_before_calls"]["remesh_attempts"] == 1
    if failure in {
        "solve_exception",
        "hidden_retry",
        "auto_remesh",
        "checkpoint",
        "advance",
        "cold",
    }:
        assert summary["debits"]["reserved_before_calls"]["newton_allowance"] == 7
    fresh_standard_attempt(f)
    with pytest.raises(action.Refusal, match="persistent action/grant replay refused"):
        checked(f)


def test_cross_process_claim_cannot_replay_under_a_new_output(contract):
    f = contract
    action.Budget(checked(f)).claim()
    fresh_standard_attempt(f)
    # Construct the child declaration from immutable fixture files. The replay
    # check, not the metadata output restriction, must stop the new process.
    raw = {
        "policy": f.policy,
        "policy_record": f.policy_record,
        "grant": f.grant,
        "ledger_authority": action.read_object(action.bound(f.grant["ledger_authority"])),
    }
    child = f.policy_path.with_name("child-declaration.json")
    write(child, raw)
    code = """import importlib.abc, json, pathlib, sys
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if any(p.startswith(("pyoomph", "_pyoomph")) for p in fullname.split(".")): raise ImportError("DENIED")
sys.meta_path.insert(0, Guard())
from runners.paper_same_bond_remesh import Budget, Refusal
try: Budget(json.loads(pathlib.Path(sys.argv[1]).read_text())).claim()
except Refusal as e:
 print(str(e)); raise SystemExit(0)
raise SystemExit(7)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(child)],
        cwd=action.ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "replay" in result.stdout
    assert not Path(f.policy["output"]).exists()


@pytest.mark.parametrize("phase_name", ["initialise", "load", "checkpoint", "freshcold"])
def test_native_newton_entry_outside_polish_refused(contract, phase_name):
    budget = action.Budget(checked(contract))
    budget.claim()
    phase = {"polish": False, "explicit_remesh": False, "callbacks": 0, "name": phase_name}
    accounting = action.NativeEntryAccounting(FakeProblem(), phase, budget)
    with pytest.raises(ValueError):
        accounting.before_newton()
    assert budget.used["newton_allowance"] == 0


@pytest.mark.parametrize("allowance", [True, False, 0, -1, 1.5, 8])
def test_actual_entry_allowance_cannot_escape_grant(contract, allowance):
    budget = action.Budget(checked(contract))
    budget.claim()
    problem = FakeProblem()
    problem.max_newton_iterations = allowance
    accounting = action.NativeEntryAccounting(problem, {"polish": True}, budget)
    with pytest.raises(ValueError):
        accounting.before_newton()
    assert budget.used["newton_allowance"] == 0


def test_method_guards_debit_before_failure_and_forbid_second_remesh(contract):
    budget = action.Budget(checked(contract))
    budget.claim()
    seen = []

    def before(operation):
        seen.append(operation)
        assert budget.used[operation] == 1
        events = list(budget.events.glob("*.json"))
        assert any(action.read_object(p)["operation"] == operation for p in events)

    p = FakeProblem(before)
    phase = {"explicit_remesh": True}
    action.install_call_guards(p, phase, budget)
    p.raise_remesh = True
    with pytest.raises(RuntimeError):
        p.force_remesh()
    with pytest.raises(ValueError):
        p.force_remesh()
    assert seen == ["remesh_attempts"]
    assert budget.used["remesh_attempts"] == 1


def test_expired_grant_stops_next_native_like_call_without_refund(contract):
    budget = action.Budget(checked(contract))
    budget.claim()
    budget.debit("initialise")
    budget.d["grant"]["not_after_utc"] = "2000-01-01T00:00:00Z"
    with pytest.raises(ValueError):
        budget.debit("load_state")
    assert budget.used["initialise"] == 1 and budget.used["load_state"] == 0


def test_postcheck_input_drift_never_constructs_backend(contract):
    f = contract
    d = checked(f)
    auth = admission(f)
    f.summary_path.write_text("{}")
    backend = FakeBackend(f)
    with pytest.raises(ValueError):
        action.execute(d, auth, backend=backend)
    assert backend.calls == []
    assert list((f.ledger / "actions").iterdir()) == []


def test_a_boolean_admission_is_not_a_bound_operational_record(contract):
    d = checked(contract)
    with pytest.raises(ValueError):
        action.execute(d, True, backend=FakeBackend(contract))
    assert list((contract.ledger / "actions").iterdir()) == []


def test_legacy_execute_and_polish_are_not_dispatch_targets(contract, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("legacy dispatch reached")

    monkeypatch.setattr(action.model, "run_model", forbidden)
    monkeypatch.setattr(action.model, "polish_confined_state", forbidden)
    monkeypatch.setattr(action.corner, "execute_transition", forbidden)
    f = contract
    result = action.execute(checked(f), admission(f), backend=FakeBackend(f))
    assert result["bond"] == f.packet["stage"]["bond"]


def test_callback_count_is_separate_from_unobserved_actual_updates(contract):
    budget = action.Budget(checked(contract))
    budget.claim()
    phase = {"polish": True, "callbacks": 0}
    accounting = action.NativeEntryAccounting(FakeProblem(), phase, budget)
    accounting.before_newton()
    accounting.after_step()
    accounting.after_step()
    assert phase["callbacks"] == 2
    assert budget.receipt()["actual_updates"] is None
    assert budget.receipt()["reserved_before_calls"]["newton_allowance"] == 7


def test_expired_separate_admission_stops_before_next_native_boundary(contract):
    budget = action.Budget(checked(contract))
    budget.claim()
    budget.admission_deadline = "2000-01-01T00:00:00Z"
    with pytest.raises(ValueError):
        budget.debit("construct")
    assert budget.used["construct"] == 0


def test_interrupted_secondary_index_does_not_allow_action_replay(contract):
    f = contract
    action.Budget(checked(f)).claim()
    # Simulate a crash after the authoritative grant claim but before its
    # secondary action index became durable. The grant's embedded ID survives.
    (f.ledger / "actions" / (f.policy["action_id"] + ".json")).unlink()
    f.grant["grant_id"] = "different-new-grant"
    sync(f)
    with pytest.raises(ValueError, match="replay"):
        checked(f)


def test_partial_claim_file_fails_closed_instead_of_restoring_allowance(contract):
    f = contract
    (f.ledger / "grants" / "crashed-write.json").write_text("{partial")
    with pytest.raises(ValueError):
        checked(f)


def test_lazy_backend_measures_preserve_native_walker_coordinate_order(contract, monkeypatch):
    from types import SimpleNamespace

    f = contract
    d = checked(f)
    budget = action.Budget(d)
    budget.claim()
    values = {
        key: copy.deepcopy(f.summary[key])
        for key in (
            "stationary_residual_linf",
            "lower_pressure_rms",
            "lower_flux",
            "upper_flux",
            "gas_volume",
            "surface_volume",
            "checks",
        )
    }
    monkeypatch.setattr(action.corner, "_native_measures", lambda problem, case: values)
    p = SimpleNamespace(
        case=f.case,
        get_global_parameter=lambda name: SimpleNamespace(
            value=d["restart"]["stage"]["bond"] if name == "Bo" else f.case["physics"]["ca_in"]
        ),
        _paper_mesh_template=SimpleNamespace(
            _get_template=lambda: SimpleNamespace(corner_refinement_active=True)
        ),
        get_bifurcation_tracking_mode=lambda: "",
        get_dof_description=lambda: ([0, 1], ["globals/U", "gas_volume/pressure"]),
        interface_polyline=lambda: ([1.0, 2.0, 3.0], [0.0, 0.5, 0.0]),
        frame_speed=lambda: 0.03,
        observable=lambda name, domain: 2 * values["gas_volume"],
    )
    measured = action.NativeBackend().measures((p, {"budget": budget}), d)
    assert measured["interface_solver_r_z"] == [[0.0, 1.0], [0.5, 2.0], [0.0, 3.0]]
    assert measured["physical_gas_mean_pressure"] == 2.0
    assert measured["gas_pressure_multiplier_is_physical_mean"] is False


@pytest.fixture
def production_adapter(contract, monkeypatch):
    from types import SimpleNamespace

    from runners.extract_paper_port import preserving_context

    f = contract
    instances = []

    class PinnedNodal:
        pass

    class Hooks:
        pass

    class NativeFake(FakeProblem):
        def __init__(self, case):
            super().__init__()
            self.case = case
            self.hooks = []
            self.mesh_interpolator = PinnedNodal
            self._paper_mesh_template = SimpleNamespace(
                _get_template=lambda: SimpleNamespace(corner_refinement_active=True)
            )

        def __enter__(self):
            assert self.hooks and self.inversion_remesh_max_retries == 0
            return self

        def __exit__(self, *args):
            return False

        def __iadd__(self, hook):
            self.hooks.append(hook)
            return self

        def set_output_directory(self, value):
            self.output = Path(value)

        def set_linear_solver(self, value):
            assert value == "superlu"

        def set_c_compiler(self, value):
            assert value == "system"

        def get_global_parameter(self, name):
            return SimpleNamespace(
                value=f.packet["stage"]["bond"] if name == "Bo" else f.case["physics"]["ca_in"]
            )

        def get_bifurcation_tracking_mode(self):
            return ""

        def get_dof_description(self):
            return ([0, 1], ["globals/U", "gas_volume/pressure"])

        def interface_polyline(self):
            return ([1.0, 2.0, 3.0], [0.0, 0.5, 0.0])

        def frame_speed(self):
            return 0.03

        def observable(self, name, domain):
            return 2 * f.summary["gas_volume"]

        def force_remesh(self):
            for hook in self.hooks:
                hook.actions_before_remeshing([])
            return super().force_remesh()

        def solve(self, **kwargs):
            assert kwargs["spatial_adapt"] == 0 and kwargs["do_not_set_IC"] is True
            assert "timestep" not in kwargs
            self.max_newton_iterations = kwargs["max_newton_iterations"]
            for hook in self.hooks:
                hook.actions_before_newton_solve()
            for hook in self.hooks:
                hook.actions_after_newton_step()

    def build(case, initial_bond):
        assert initial_bond == f.packet["stage"]["bond"]
        p = NativeFake(case)
        instances.append(p)
        return p

    monkeypatch.setattr(action.model, "build_problem", build)
    monkeypatch.setattr(
        action.NativeBackend, "dependencies", lambda self: (Hooks, PinnedNodal, preserving_context)
    )

    def load(p, case, output, restart, azimuthal):
        assert (output / "run-manifest.json").is_file() and (output / "progress.jsonl").is_file()
        assert Path(restart["state"]["path"]).is_relative_to(output / "owned-inputs")
        assert (
            Path(restart["state"]["path"]).read_bytes()
            == Path(f.packet["state"]["path"]).read_bytes()
            or output.name == "cold"
        )
        p.load_state(restart["state"]["path"])
        action.runner.append_progress(output, {"event": "actual_helper_stub_load"})

    def checkpoint(p, case, output, index, azimuthal):
        assert (output / "run-manifest.json").is_file() and (output / "progress.jsonl").is_file()
        handle = (p, {"budget": SimpleNamespace(debit=lambda *args: None)})
        value = FakeBackend(f).checkpoint(
            handle, {"restart": f.packet}, output, SimpleNamespace(debit=lambda *args: None)
        )
        action.runner.append_progress(output, {"event": "actual_helper_stub_checkpoint"})
        return value

    values = {
        k: copy.deepcopy(f.summary[k])
        for k in (
            "stationary_residual_linf",
            "lower_pressure_rms",
            "lower_flux",
            "upper_flux",
            "flux_absolute_error",
            "gas_volume",
            "surface_volume",
            "volume_relative_error",
            "volume_integral_relative_error",
            "checks",
        )
    }
    monkeypatch.setattr(action.model, "_load_stationary_restart", load)
    monkeypatch.setattr(action.model, "_checkpoint_stationary_state", checkpoint)
    monkeypatch.setattr(action.corner, "_native_measures", lambda p, c: values)
    return SimpleNamespace(f=f, instances=instances, cls=PinnedNodal)


def test_default_production_adapter_paths_use_owned_inputs_progress_and_hooks(production_adapter):
    f = production_adapter.f
    result = action.execute(checked(f), admission(f))
    assert result["fresh_cold_verified"] is True
    assert len(production_adapter.instances) == 2
    assert result["remesh"]["observed_interpolator_class"].endswith("PinnedNodal")
    assert result["remesh"]["runtime_interpolator_verified"] is True
    for p in production_adapter.instances:
        assert p.hooks and p.inversion_remesh_max_retries == 0
    assert (Path(f.policy["output"]) / "cold/progress.jsonl").is_file()


@pytest.mark.parametrize("bad", [-1, 2, True, 0.5, "1", [0]])
def test_production_multiplier_check_rejects_bad_type_indices(production_adapter, bad):
    f = production_adapter.f
    d = checked(f)
    budget = action.Budget(d)
    budget.claim()
    p = action.model.build_problem(f.case, initial_bond=f.packet["stage"]["bond"])
    p.get_dof_description = lambda: ([0, bad], ["globals/U", "gas_volume/pressure"])
    with pytest.raises(ValueError):
        action.NativeBackend().measures((p, {"budget": budget}), d)


def test_wrong_interpolator_refused_before_native_remesh(production_adapter):
    f = production_adapter.f
    d = checked(f)
    budget = action.Budget(d)
    budget.claim()
    with action.NativeBackend().session(d, Path(f.policy["output"]), budget) as handle:
        handle[0].mesh_interpolator = object()
        with pytest.raises(ValueError):
            action.NativeBackend().remesh(handle, d)
    assert budget.used["remesh_attempts"] == 0


def test_setup_manifest_failure_spends_no_grant(contract, monkeypatch):
    f = contract

    def failing(output, identity, manifest):
        output.mkdir()
        (output / "run-manifest.json").write_text("winner")
        raise FileExistsError("exclusive manifest collision")

    monkeypatch.setattr(action, "claim_output", failing)
    with pytest.raises(OSError):
        action.execute(checked(f), admission(f), backend=FakeBackend(f))
    assert list((f.ledger / "actions").iterdir()) == []
    assert (Path(f.policy["output"]) / "run-manifest.json").read_text() == "winner"
    assert not (Path(f.policy["output"]) / "summary.json").exists()


def test_failure_after_output_claim_before_budget_emits_unreserved_summary(contract, monkeypatch):
    f = contract
    original = action.verify_source
    calls = []

    def fail_after_claim(component):
        calls.append(component)
        if len(calls) == 3:  # checked(), execute re-admission, then post-claim verification.
            raise action.Refusal("injected post-claim source refusal")
        return original(component)

    monkeypatch.setattr(action, "verify_source", fail_after_claim)
    backend = FakeBackend(f)
    with pytest.raises(action.Refusal, match="injected post-claim source refusal"):
        action.execute(checked(f), admission(f), backend=backend)
    output = Path(f.policy["output"])
    assert (output / "run-manifest.json").is_file()
    summary = action.read_object(output / "summary.json")
    assert summary["debits"]["reservation_state"] == "NOT_ATTEMPTED"
    assert summary["debits"]["whole_grant_spent"] is None
    assert summary["phase_completion_reached"] is False
    assert backend.calls == []
    for name in ("actions", "grants", "events"):
        assert list((f.ledger / name).iterdir()) == []


def test_initial_manifest_claim_detects_foreign_entry_race(contract, monkeypatch):
    f = contract
    d = checked(f)
    output = Path(f.policy["output"])
    real_open = action.os.open

    def racing_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if path == "run-manifest.json" and kwargs.get("dir_fd") is not None:
            (output / "foreign").write_text("retained foreign race evidence")
        return fd

    monkeypatch.setattr(action.os, "open", racing_open)
    with pytest.raises(
        action.Refusal, match="runtime gained foreign entries during initial manifest claim"
    ):
        action.claim_output(output, d["policy"]["output_identity"], {"owned": True})
    assert action.read_object(output / "run-manifest.json") == {"owned": True}
    assert (output / "foreign").read_text() == "retained foreign race evidence"
    assert not (output / "summary.json").exists()
    assert list((f.ledger / "grants").iterdir()) == []


def test_grant_expiring_during_final_context_exit_is_not_success(contract, monkeypatch):
    from datetime import UTC
    from datetime import datetime as RealDatetime

    f = contract
    f.grant["not_after_utc"] = "2098-01-01T00:00:00Z"
    sync(f)
    clock = {"late": False}

    class Clock(RealDatetime):
        @classmethod
        def now(cls, tz=None):
            return RealDatetime(2098 if clock["late"] else 2097, 1, 2, tzinfo=UTC)

    monkeypatch.setattr(action, "datetime", Clock)

    class Late(FakeBackend):
        @contextmanager
        def session(self, d, directory, budget):
            with super().session(d, directory, budget) as handle:
                yield handle
            if directory.name == "cold":
                clock["late"] = True

    with pytest.raises(ValueError, match="expired"):
        action.execute(checked(f), admission(f), backend=Late(f))
    assert (
        action.read_object(Path(f.policy["output"]) / "summary.json")["phase_completion_reached"]
        is False
    )


@pytest.mark.parametrize("mode", ["hidden_retry", "initialise_newton"])
def test_production_hook_guard_refuses_unbound_entries(production_adapter, monkeypatch, mode):
    original = action.model.build_problem

    def build(*args, **kwargs):
        p = original(*args, **kwargs)
        if mode == "hidden_retry":
            old = p.solve

            def retry(**options):
                old(**options)
                p.hooks[0].actions_before_newton_solve()

            p.solve = retry
        else:

            def early():
                p.hooks[0].actions_before_newton_solve()

            p.initialise = early
        return p

    monkeypatch.setattr(action.model, "build_problem", build)
    f = production_adapter.f
    with pytest.raises(ValueError):
        action.execute(checked(f), admission(f))
    assert (
        action.read_object(Path(f.policy["output"]) / "summary.json")["phase_completion_reached"]
        is False
    )


@pytest.mark.parametrize("fault", ["first_partial", "secondary", "events"])
def test_interrupted_claim_reservation_readiness(contract, monkeypatch, fault):
    f = contract
    d = checked(f)
    b = action.Budget(d)
    original = action.exclusive
    if fault == "events":
        original_mkdir = Path.mkdir

        def mkdir(path, *args, **kwargs):
            if path == f.ledger / "events" / f.policy["action_id"]:
                raise OSError("events failure")
            return original_mkdir(path, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", mkdir)
    else:

        def write(path, value):
            if fault == "first_partial" and path.parent.name == "grants":
                path.write_text("{partial")
                raise OSError("uncertain first write")
            if fault == "secondary" and path.parent.name == "actions":
                raise OSError("secondary failure")
            return original(path, value)

        monkeypatch.setattr(action, "exclusive", write)
    with pytest.raises(OSError):
        b.claim()
    receipt = b.receipt()
    assert receipt["reservation_state"] == ("UNKNOWN" if fault == "first_partial" else "RESERVED")
    assert receipt["whole_grant_spent"] is (None if fault == "first_partial" else True)
    assert receipt["claim_initialised"] is False
    with pytest.raises(ValueError):
        b.debit("construct")


def test_preexisting_events_refused_before_reservation(contract):
    f = contract
    (f.ledger / "events" / f.policy["action_id"]).mkdir()
    with pytest.raises(ValueError):
        checked(f)
    assert list((f.ledger / "grants").iterdir()) == []


def test_post_checkpoint_numbers_are_the_published_candidate(contract):
    class Drift(FakeBackend):
        after = False

        def checkpoint(self, *args):
            value = super().checkpoint(*args)
            self.after = True
            return value

        def measures(self, *args):
            value = super().measures(*args)
            if self.after:
                value["stationary_residual_linf"] = 2e-12
            return value

    f = contract
    result = action.execute(checked(f), admission(f), backend=Drift(f))
    assert (
        result["stationary_residual_linf"]
        == result["candidate_measures"]["stationary_residual_linf"]
        == 2e-12
    )
    assert result["pre_checkpoint_measures"]["stationary_residual_linf"] == 1e-12


def test_remeshing_solve_snapshot_is_counted_before_entry(contract):
    f = contract
    b = action.Budget(checked(f))
    b.claim()
    p = FakeProblem()
    phase = {"explicit_remesh": False, "polish": True, "callbacks": 0}

    def snapshot():
        p.save_state()
        return b"software"

    def restore(value):
        p.load_state(value)

    p._snapshot_state = snapshot
    p._restore_state = restore
    action.install_call_guards(p, phase, b)

    def loader():
        p.load_state("owned")
        for _ in range(5):
            p._snapshot_state()
        p._restore_state(b"software")
        p.get_residuals()

    loader()
    p._snapshot_state()  # a186 inversion wrapper snapshots even with zero retries.
    action.NativeEntryAccounting(p, phase, b).before_newton()
    for _ in range(6):
        p._snapshot_state()
    p._restore_state(b"software")
    p.save_state()
    p.load_state("checkpoint")
    p.get_residuals()
    p.get_residuals()
    loader()
    for _ in range(4):
        p.get_residuals()
    assert {
        k: b.used[k] for k in ["snapshot", "save_state", "load_state", "restore", "get_residuals"]
    } == {"snapshot": 17, "save_state": 18, "load_state": 6, "restore": 3, "get_residuals": 8}


def test_helper_empty_runtime_execute_records_real_runner(contract):
    f = contract
    output = Path(f.policy["output"])
    output.mkdir()
    f.policy["output_identity"] = {
        "mode": "precreated_empty",
        "parent": action.directory_identity(output.parent),
        "directory": action.directory_identity(output, timestamps=True),
    }
    sync(f)
    result = action.execute(checked(f), admission(f), backend=FakeBackend(f))
    manifest = action.read_object(output / "run-manifest.json")
    assert result["phase_completion_reached"] is True
    assert manifest["runner"] == {
        "path": str(action.ROOT / action.DRIVER),
        "sha256": f.policy["driver_sha256"],
    }


def test_real_exclusive_manifest_collision_never_writes_winner_summary(contract, monkeypatch):
    import os

    f = contract
    out = Path(f.policy["output"])
    out.mkdir()
    f.policy["output_identity"] = {
        "mode": "precreated_empty",
        "parent": action.directory_identity(out.parent),
        "directory": action.directory_identity(out, timestamps=True),
    }
    sync(f)
    d = checked(f)
    auth = admission(f)
    old = os.open

    def race(path, flags, *args, **kwargs):
        if path == "run-manifest.json" and "dir_fd" in kwargs:
            fd = old(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=kwargs["dir_fd"])
            os.write(fd, b"winner")
            os.close(fd)
        return old(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", race)
    with pytest.raises(FileExistsError):
        action.execute(d, auth, backend=FakeBackend(f))
    assert (out / "run-manifest.json").read_text() == "winner"
    assert not (out / "summary.json").exists() and not list((f.ledger / "actions").iterdir())
