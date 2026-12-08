"""One-step/two-step software orchestration with real immutable metadata helpers."""

from __future__ import annotations

import ast
import copy
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from test_paper_ca_step_admission import (
    checked,
    dump_header,
    make_policy,
    record,
    strict_record,
    write,
)
from test_paper_ca_step_admission import contract as contract_fixture
from test_paper_ca_step_admission import deny_native as denial_fixture

from runners import paper_ca_step as action


@pytest.fixture
def contract(tmp_path, monkeypatch):
    return contract_fixture.__wrapped__(tmp_path, monkeypatch)


@pytest.fixture(autouse=True)
def deny_native(monkeypatch):
    yield from denial_fixture.__wrapped__(monkeypatch)


def admission(f, policy=None, policy_record=None):
    policy = f.step_policy if policy is None else policy
    policy_record = f.step_record if policy_record is None else policy_record
    evidence = write(f.meta / "operational-fixture.json", {"software_double_only": True})
    return write(f.meta / f"admission-{policy['index']}.json", {
        "schema": action.SCHEMA + "/admission", "policy": policy_record,
        "grant": policy["budget"], "not_after_utc": policy["not_after_utc"],
        "operational_evidence": [evidence]})


def command_for(d, admission_record):
    return [sys.executable, str(action.ROOT / action.DRIVER), d["policy"]["case"]["path"],
        "--out", d["policy"]["output"], "--policy", d["policy_record"]["path"],
        "--policy-sha256", d["policy_record"]["sha256"], "--execute",
        "--admission", admission_record["path"],
        "--admission-sha256", admission_record["sha256"]]


def execute_step(d, admission_record, *, backend):
    return action.execute_step(d, admission_record,
        command=command_for(d, admission_record), backend=backend)


class Problem:
    def __init__(self, d):
        self.sig = copy.deepcopy(d["parent"]["signature"])
        self.case = copy.deepcopy(d["parent"]["case"])
        self.metrics = copy.deepcopy(d["parent"]["qualification"]["measurements"][0])
        self._hooks = []

    def load_state(self):
        pass

    def save_state(self):
        pass

    def get_residuals(self):
        pass

    def _snapshot_state(self):
        self.save_state()
        return copy.deepcopy((self.sig, self.case, self.metrics))

    def _restore_state(self, snapshot):
        self.load_state()
        self.sig, self.case, self.metrics = copy.deepcopy(snapshot)

    def solve(self, **kwargs):
        self.max_newton_iterations = kwargs["max_newton_iterations"]
        self.steady_newton_solve(0)

    def steady_newton_solve(self, spatial_adapt):
        self.metrics["frame_speed"] += 0.01
        self.sig["frame_speed"] = self.metrics["frame_speed"]
        self.sig["arrays"]["free_dofs"]["sha256"] = "1" * 64

    def force_remesh(self):
        return True

    def solve_eigenproblem(self):
        pytest.fail("eigen escaped interception")

    run = solve_eigenproblem
    arclength_continuation = solve_eigenproblem
    activate_bifurcation_tracking = solve_eigenproblem
    shift_time_values = solve_eigenproblem
    assemble_eigenproblem_matrices = solve_eigenproblem


class Backend(action.NativeBackend):
    def __init__(self, fault=None):
        self.fault, self.calls, self.problem = fault, [], None

    def require_supported(self):
        # Explicit software backend, no numerical or native support claim.
        pass

    @contextmanager
    def session(self, d, output, budget):
        assert (output / "run-manifest.json").is_file()
        assert (Path(d["ledger_authority"]["ledger_root"]) / "grants" /
                (d["grant"]["grant_id"] + ".json")).is_file()
        budget.debit("construct")
        budget.debit("initialise")
        self.calls.append("construct")
        self.problem = Problem(d)
        if self.calls.count("construct") == 1:
            self.loaded_lhat = self.problem.metrics["Lhat"]
        elif self.fault == "restoration":
            # Cold geometry comes from the checkpoint, independently of a bad
            # post-restore diagnostic scalar returned by the warm double.
            self.problem.metrics["Lhat"] = self.loaded_lhat
        yield self.problem
        self.calls.append("cleanup")
        if self.fault == "cleanup":
            raise RuntimeError("software cleanup failure")

    def load(self, p, d, output):
        self.calls.append("load_parent_own_case")
        assert p.case == d["parent"]["case"]
        with self.operation("load"):
            p.load_state()
        if self.fault == "load":
            raise RuntimeError("software load failure")
        if self.fault == "signature":
            p.sig["serialized_state"]["payload_sha256"] = "0" * 64
        if self.fault == "parent_scalar":
            p.metrics["lower_flux"] += 1e-12

    def signature(self, p):
        p._snapshot_state()
        self.calls.append("signature")
        return copy.deepcopy(p.sig)

    def snapshot(self, p):
        return p._snapshot_state()

    def verify_runtime(self, p, case):
        assert p.case == case
        if self.fault == "grading" and "assign_ca_only" in self.calls and "rollback" not in self.calls:
            raise ValueError("software changed grading")

    def assign_ca(self, p, case):
        self.calls.append("assign_ca_only")
        p.sig["parameters"]["Ca_in"] = case["physics"]["ca_in"]
        p.case = copy.deepcopy(case)
        if self.fault == "assignment":
            p.sig["arrays"]["free_dofs"]["sha256"] = "0" * 64

    def measures(self, p, case):
        self.calls.append("measure")
        assert p.case == case
        p.get_residuals()
        values = copy.deepcopy(p.metrics)
        if self.fault == "gate" and "assign_ca_only" in self.calls:
            values["lower_pressure_rms"] = 2e-6
        if (self.fault == "restoration" and "checkpoint_full_restore" in self.calls
                and self.calls.count("construct") == 1):
            values["Lhat"] += 0.01
        return values

    def restore(self, p, snapshot):
        self.calls.append("rollback")
        with self.operation("restore"):
            p._restore_state(snapshot)

    def checkpoint(self, p, d, output):
        self.calls.append("checkpoint_full_restore")
        if self.fault == "checkpoint":
            raise RuntimeError("software checkpoint failure")
        if self.fault == "checkpoint_state":
            p.sig["arrays"]["free_dofs"]["sha256"] = "0" * 64
        index = len(action.model.stationary_bond_schedule(d["case"])) - 1
        directory = output / "checkpoints" / f"bond_{index:03d}"
        directory.mkdir(parents=True)
        mesh = directory / "mesh.msh"
        mesh.write_bytes(b"SOFTWARE ONLY mesh")
        state = directory / "state.dump"
        state.write_bytes(dump_header(mesh.name))
        sig = copy.deepcopy(p.sig)
        roundtrip = {"verified": True, "layout": sig["layout"], "stationary_residual_linf": 1e-12,
            "before": sig, "after": sig,
            "bc_preparation": {"verified": True, "before": sig, "after": sig},
            "snapshot_restore": {"verified": True, "before": sig, "after": sig}}
        packet = {"schema": action.runner.RESUME_SCHEMA,
            "parent_manifest": record(output / "run-manifest.json"),
            "case_sha256": d["policy"]["case"]["sha256"], "azimuthal_stability": False,
            "state": {**record(state), "format": "portable_file"},
            "mesh_reference_base": str(directory), "meshes": [{**record(mesh), "stored_path": mesh.name}],
            "stage": {"kind": "completed_polish", "bond_index": index,
                "bond": d["case"]["physics"]["bond"], "ca_in": d["case"]["physics"]["ca_in"],
                "bc_mode": sig["bc_cache_marker"]}, "roundtrip": roundtrip}
        write(directory / "resume.json", packet)
        with self.operation("checkpoint"):
            snapshot = p._snapshot_state()
            p._restore_state(snapshot)
        return {"bond_index": index, "bond": d["case"]["physics"]["bond"],
                "resume_packet": str((directory / "resume.json").relative_to(output))}


def mock_polish(backend, monkeypatch):
    def polish(p, case, output, label):
        backend.calls.append("existing_polish_under_child_case")
        assert p.case == case and label == "ca-step"
        p.solve(max_newton_iterations=2, do_not_set_IC=True)
        if backend.fault == "extra_solve":
            p.solve(max_newton_iterations=2, do_not_set_IC=True)
        if backend.fault == "extra_remesh":
            p.force_remesh()
            p.force_remesh()
        if backend.fault == "polish":
            raise RuntimeError("software polish failure")
        if backend.fault in {"eigen", "time", "continuation", "bifurcation", "caught_eigen"}:
            operation = {"eigen": "solve_eigenproblem", "time": "shift_time_values",
                "continuation": "arclength_continuation", "bifurcation": "activate_bifurcation_tracking",
                "caught_eigen": "solve_eigenproblem"}[backend.fault]
            try:
                getattr(p, operation)()
            except ValueError:
                if backend.fault != "caught_eigen":
                    raise
        if backend.fault == "bc_marker":
            p.sig["bc_cache_marker"] = "stationary"
            p.sig["serialized_state"]["bc_cache_marker"] = "stationary"
        if backend.fault == "registry":
            p._hooks.append(object())
        return {"status": "converged", "updates_total": 2, "stage_updates": 2, "remeshes_total": 0}

    monkeypatch.setattr(action.model, "polish_confined_state", polish)


def child_record(f, policy, result, tag):
    out = Path(policy["output"])
    parent = {"schema": action.SCHEMA + "/parent", "kind": "ca_child", "case": policy["case"],
        "packet": record(out / result["stationary_phase"]["verified_checkpoint"]["resume_packet"]),
        "summary": record(out / "summary.json"), "qualification": record(out / "summary.json"),
        "strict_consumption": {}}
    parent["strict_consumption"] = strict_record(f.work / "child-authority" / tag, parent, result)
    return write(f.work / "child-authority" / tag / "parent.json", parent)


def test_one_step_order_and_last_success_write(contract, monkeypatch):
    f, backend = contract, Backend()
    mock_polish(backend, monkeypatch)
    events = []
    old_progress, old_exclusive = action.runner.append_progress, action.shared.exclusive

    def progress(out, payload, **kwargs):
        events.append(payload["event"])
        return old_progress(out, payload, **kwargs)

    def exclusive(path, value):
        events.append(Path(path).name)
        return old_exclusive(path, value)

    monkeypatch.setattr(action.runner, "append_progress", progress)
    monkeypatch.setattr(action.shared, "exclusive", exclusive)
    d = checked(f)
    before = action.final.tree_inventory(f.parent.parent)
    result = execute_step(d, admission(f), backend=backend)
    assert backend.calls.index("load_parent_own_case") < backend.calls.index("assign_ca_only")
    assert backend.calls.index("measure") < backend.calls.index("assign_ca_only")
    assert backend.calls.index("assign_ca_only") < backend.calls.index("existing_polish_under_child_case")
    assert backend.calls.index("checkpoint_full_restore") < backend.calls.index("cleanup")
    assert events[-2:] == ["ca_step_complete", "summary.json"]
    assert action.final.tree_inventory(f.parent.parent) == before
    assert result["observations"]["actual_updates"] is None
    assert result["observations"]["step_callbacks_observed"] == 2
    assert result["budget"]["reserved_before_calls"]["newton_allowance"] == 2
    assert result["corner_lineage"] == d["corner_lineage"]
    whole = action.shared.read_object(f.ledger / "grants" / (f.grant["grant_id"] + ".json"))
    assert whole["whole_new_allowance_reserved"] == f.grant["remaining_new_allowances"]
    assert whole["refunds"] is False


def test_main_manifests_preserve_consumed_arguments(contract, monkeypatch):
    f, backend = contract, Backend()
    mock_polish(backend, monkeypatch)
    d = checked(f)
    policy = d["policy"]
    execution_admission = admission(f)
    command = command_for(d, execution_admission)
    monkeypatch.setattr(sys, "argv", ["pytest", "unrelated-host-argument"])
    monkeypatch.setattr(action, "NativeBackend", lambda: backend)
    assert action.main(command[2:]) == 0
    for directory in (Path(policy["output"]), Path(policy["output"]) / "cold"):
        manifest = json.loads((directory / "run-manifest.json").read_text())
        assert manifest["argv"] == command
        assert manifest["case_path"] == command[2]
        assert manifest["runner"]["path"] == command[1]
        assert isinstance(manifest["argv"], list) and all(
            isinstance(part, str) and part for part in manifest["argv"])
        parsed = action.argument_parser().parse_args(manifest["argv"][2:])
        assert {"path": str(parsed.policy), "sha256": parsed.policy_sha256} == d["policy_record"]
        assert {"path": str(parsed.admission), "sha256": parsed.admission_sha256} == execution_admission


@pytest.mark.parametrize("selector", ["case", "--out", "--policy", "--policy-sha256",
    "--admission", "--admission-sha256"])
def test_mismatched_command_refuses_before_claim(contract, selector):
    f, backend = contract, Backend()
    d, bound = checked(f), admission(f)
    command = command_for(d, bound)
    command[2 if selector == "case" else command.index(selector) + 1] += "-different"
    before = action.final.tree_inventory(f.work)
    with pytest.raises(ValueError, match="execution command differs"):
        action.execute_step(d, bound, command=command, backend=backend)
    assert action.final.tree_inventory(f.work) == before
    assert not backend.calls


def test_two_step_typed_lineage_real_restart_under_own_case(contract, monkeypatch):
    f = contract
    first = Backend(); mock_polish(first, monkeypatch)
    root_target = checked(f)["corner_lineage"]["target_case_sha256"]
    result = execute_step(checked(f), admission(f), backend=first)
    parent = child_record(f, f.step_policy, result, "first")
    admitted = action.admit_parent(parent, component=f.component, environment=f.environment)
    assert admitted["index"] == 0
    assert admitted["case"] != f.case
    assert admitted["restart"]["case_sha256"] == f.path["cases"][0]["sha256"]
    policy, policy_record = make_policy(f, 1, parent)
    d = action.prepare_step(policy_record, component=f.component, environment=f.environment)
    second = Backend(); mock_polish(second, monkeypatch)
    result2 = execute_step(d, admission(f, policy, policy_record), backend=second)
    parent2 = child_record(f, policy, result2, "second")
    admitted2 = action.admit_parent(parent2, component=f.component, environment=f.environment)
    assert admitted2["index"] == 1
    assert admitted2["corner_lineage"]["target_case_sha256"] == root_target
    assert admitted2["summary"]["ca_lineage"]["parent"] == parent
    with pytest.raises(ValueError):
        execute_step(d, admission(f, policy, policy_record), backend=second)


@pytest.mark.parametrize("fault", ["signature", "parent_scalar", "load", "assignment", "polish",
    "gate", "checkpoint", "restoration", "bc_marker", "eigen", "time", "continuation",
    "bifurcation", "caught_eigen", "registry", "cleanup", "grading", "checkpoint_state"])
def test_failures_do_not_publish_a_parent(contract, monkeypatch, fault):
    f, backend = contract, Backend(fault)
    mock_polish(backend, monkeypatch)
    d = checked(f)
    with pytest.raises((ValueError, RuntimeError)):
        execute_step(d, admission(f), backend=backend)
    output = Path(f.step_policy["output"])
    assert not (output / "summary.json").exists()
    failure = action.shared.read_object(output / "ca-step-failure.json")
    assert failure["native_qualified"] is False
    assert failure["refunds"] is False
    if fault in {"assignment", "polish", "gate", "checkpoint", "bc_marker",
                 "eigen", "time", "continuation", "bifurcation", "caught_eigen", "grading", "checkpoint_state"}:
        assert "rollback" in backend.calls
        assert backend.problem.sig == d["parent"]["signature"]
        assert backend.problem.case == d["parent"]["case"]


@pytest.mark.parametrize("fault", ["progress", "summary_before", "summary_after", "cleanup"])
def test_publication_failure_cannot_be_consumed(contract, monkeypatch, fault):
    f, backend = contract, Backend("cleanup" if fault == "cleanup" else None)
    mock_polish(backend, monkeypatch)
    old_progress, old_exclusive = action.runner.append_progress, action.shared.exclusive

    def progress(out, payload, **kwargs):
        if fault == "progress" and payload["event"] == "ca_step_complete":
            raise OSError("software final progress failure")
        return old_progress(out, payload, **kwargs)

    def exclusive(path, value):
        if Path(path).name == "summary.json" and fault.startswith("summary_"):
            if fault == "summary_after":
                old_exclusive(path, value)
            raise OSError("software summary publication failure")
        return old_exclusive(path, value)

    monkeypatch.setattr(action.runner, "append_progress", progress)
    monkeypatch.setattr(action.shared, "exclusive", exclusive)
    with pytest.raises((OSError, RuntimeError)):
        execute_step(checked(f), admission(f), backend=backend)
    out = Path(f.step_policy["output"])
    assert (out / "ca-step-failure.json").is_file()
    if (out / "summary.json").is_file():
        # Even a write-then-fsync error cannot create an accepted contradictory parent.
        result = action.shared.read_object(out / "summary.json")
        parent = child_record(f, f.step_policy, result, "contradictory")
        with pytest.raises(ValueError, match="contradictory"):
            action.admit_parent(parent, component=f.component, environment=f.environment)


def test_lifecycle_support_check_is_metadata_only(contract):
    f = contract
    before = action.final.tree_inventory(f.work)
    action.NativeBackend().require_supported()
    assert action.final.tree_inventory(f.work) == before


def source_polish():
    """Execute the immutable helper body with only its native hook import replaced.

    NumPy remains the real software dependency. No native module is imported.
    """
    import inspect

    tree = ast.parse(inspect.getsource(action.model.polish_confined_state))
    function = tree.body[0]
    function.body = [node for node in function.body if not (
        isinstance(node, ast.ImportFrom) and node.module == "pyoomph.generic.problem")]
    namespace = {**vars(action.model), "GenericProblemHooks": object,
        "_stationary_residual": lambda problem: 0.0}
    exec(compile(ast.fix_missing_locations(tree), "immutable-polish-seam", "exec"), namespace)  # noqa: S102 - trusted repository helper, native import replaced above.
    return namespace["polish_confined_state"]


class SourcePolishProblem:
    def __init__(self):
        from types import SimpleNamespace

        self._hooks = []
        self.parameters = {name: SimpleNamespace(value=value) for name, value in
            (("Ca_in", 0.02), ("Bo", 1.56))}
        for name in ("max_newton_iterations", "newton_relaxation_factor",
                     "newton_solver_tolerance", "inversion_remesh_max_retries"):
            setattr(self, name, 1)
        self.eigen_data_in_states = False
        self._last_bc_setting = "stationary"
        self._first_step = True
        self._taken_already_an_unsteady_step = False
        self._last_step_was_stationary = True
        self._domains_to_remesh = set()
        self._remesh_requested_inside_solve = False

    def invalidate_cached_mesh_data(self):
        pass

    def __iadd__(self, hook):
        self._hooks.append(hook)
        return self

    def ntime_stepper(self):
        return 0

    def get_global_parameter(self, name):
        return self.parameters[name]

    def get_current_dofs(self):
        return ([1.0], [False])

    def interface_polyline(self):
        return ([0.0, 1.0], [0.5, 0.5])

    def observable(self, *args):
        return 1.0

    def frame_speed(self):
        return 0.03

    def _snapshot_state(self):
        return b"software snapshot only"

    def _get_inversion_reports(self):
        return 0

    def solve(self, **kwargs):
        for hook in self._hooks:
            hook.actions_before_newton_solve()
            hook.actions_after_newton_step()
            hook.actions_after_newton_solve()

    def load_state(self, *args, **kwargs):
        pass


def test_actual_polish_control_flow_owns_one_disabled_hook(tmp_path):
    p = SourcePolishProblem()
    result = source_polish()(p, {"solve": {"max_newton_iterations": 2},
        "tolerances": {"newton": 1e-8}}, tmp_path, "source-seam")
    assert result["status"] == "converged"
    assert result["updates_total"] == 1
    assert len(p._hooks) == 1 and p._hooks[0].active is False
    assert type(p._hooks[0]).__qualname__ == "polish_confined_state.<locals>.Budget"


def test_lifecycle_guard_accepts_actual_owned_hook_without_trimming(tmp_path, monkeypatch):
    from types import SimpleNamespace

    p = SourcePolishProblem()
    helper = source_polish()
    monkeypatch.setattr(action.model, "polish_confined_state", helper)
    debits = []
    with action.native_guards(p, SimpleNamespace(debit=lambda *args: debits.append(args))) as phase:
        phase["polish"] = True
        helper(p, {"solve": {"max_newton_iterations": 2},
            "tolerances": {"newton": 1e-8}}, tmp_path, "source-seam")
        phase["polish"] = False
    assert len(p._hooks) == 1 and p._hooks[0].active is False
    assert phase["owned_hook_additions"][0]["retained"] is True


def test_lifecycle_guard_accepts_required_nested_steady_entry():
    from types import SimpleNamespace

    class NestedProblem:
        def __init__(self):
            self._hooks = []
            self.max_newton_iterations = 2

        def solve(self, **kwargs):
            self.steady_newton_solve(0)

        def steady_newton_solve(self, spatial_adapt):
            assert spatial_adapt == 0

    p = NestedProblem()
    debits = []
    with action.native_guards(p, SimpleNamespace(debit=lambda *args: debits.append(args))) as phase:
        phase["polish"] = True
        p.solve(max_newton_iterations=2, do_not_set_IC=True)
        phase["polish"] = False
    assert debits == [("native_solve_entries",), ("native_solve_entries",), ("newton_allowance", 2)]


def test_lifecycle_execution_includes_fresh_cold_child(contract, monkeypatch):
    test_one_step_order_and_last_success_write(contract, monkeypatch)
    result = action.shared.read_object(Path(contract.step_policy["output"]) / "summary.json")
    assert result["observations"]["fresh_cold_child_verified"] is True
    assert result["observations"]["outer_solve_wrappers"] == 1
    assert result["budget"]["reserved_before_calls"]["native_solve_entries"] == 2
    assert result["budget"]["reserved_before_calls"]["construct"] == 2


def test_lifecycle_full_identity_uses_existing_mesh_content_fingerprint(contract, tmp_path):
    left, right = tmp_path / "left.msh", tmp_path / "right.msh"
    left.write_bytes(b"SAME OWNED SOFTWARE MESH")
    right.write_bytes(left.read_bytes())
    first = copy.deepcopy(checked(contract)["parent"]["signature"])
    second = copy.deepcopy(first)
    first["serialized_state"] = action.runner.snapshot_bc_cache_signature(
        dump_header(left.name), mesh_reference_base=tmp_path)
    second["serialized_state"] = action.runner.snapshot_bc_cache_signature(
        dump_header(right.name), mesh_reference_base=tmp_path)
    assert first["serialized_state"]["sha256"] != second["serialized_state"]["sha256"]
    assert action.native_identity(first) == action.native_identity(second)
    right.write_bytes(b"CHANGED MESH")
    second["serialized_state"] = action.runner.snapshot_bc_cache_signature(
        dump_header(right.name), mesh_reference_base=tmp_path)
    assert action.native_identity(first) != action.native_identity(second)


@pytest.mark.parametrize("mutation", ["foreign", "extra", "prefix", "list", "active", "method"])
def test_lifecycle_rejects_unowned_hook_mutation(tmp_path, monkeypatch, mutation):
    from types import SimpleNamespace

    p = SourcePolishProblem()
    prefix = object()
    p._hooks.append(prefix)
    helper = source_polish()
    monkeypatch.setattr(action.model, "polish_confined_state", helper)
    # The prefix is a real pre-existing object; this seam's solve need not call
    # methods on it. Only the new owned Budget receives simulated callbacks.
    p.solve = lambda **kwargs: None
    with pytest.raises(ValueError), action.native_guards(p, SimpleNamespace(debit=lambda *a: None)) as phase:
        phase["polish"] = True
        if mutation == "foreign":
            p._hooks.append(object())
        else:
            # Actual helper appends and deactivates its Budget, even when its
            # software solve has no callbacks (failure is expected from trials).
            with pytest.raises(IndexError):
                helper(p, {"solve": {"max_newton_iterations": 2},
                    "tolerances": {"newton": 1e-8}}, tmp_path, "hook-failure")
            if mutation == "extra":
                p._hooks.append(object())
            elif mutation == "prefix":
                p._hooks[0] = object()
            elif mutation == "list":
                p._hooks = list(p._hooks)
            elif mutation == "active":
                p._hooks[-1].active = True
                phase["polish"] = False
            else:
                type(p._hooks[-1]).remaining_updates = lambda self: 2
        p._snapshot_state()


class LifecycleTemplate:
    corner_refinement_active = True

    def __init__(self, p, remesher=None):
        self.p, self.remesher = p, remesher or object()
        self.effective = self

    def _get_template(self):
        return self.effective

    def get_problem(self):
        return self.p


class LifecycleMesh:
    def __init__(self, p, name, eqtree, template=None):
        self.p, self.name, self.eqtree, self._templatemesh = p, name, eqtree, template

    def get_problem(self):
        return self.p

    def get_full_name(self):
        return self.name

    def get_eqtree(self):
        return self.eqtree


class LifecycleProblem(SourcePolishProblem):
    def __init__(self, case):
        from types import SimpleNamespace

        super().__init__()
        self.case = copy.deepcopy(case)
        self.parameters["Ca_in"].value = case["physics"]["ca_in"]
        self._equation_system = object()
        self._paper_mesh_template = LifecycleTemplate(self)
        self._meshtemplate_list = [self._paper_mesh_template]
        self._domains_remesh_on_inversion = {self._paper_mesh_template}
        self._meshdict = {"liquid": LifecycleMesh(self, "liquid", object(), self._paper_mesh_template)}
        self._interfacemeshes = [LifecycleMesh(self, "liquid/interface", object())]
        self._domains_to_remesh = set()
        self._remesh_requested_inside_solve = False
        self.events, self.history = [], b"FULL SOFTWARE HISTORY"
        self.max_refinement_level = 0
        self.stepper = SimpleNamespace(steady=False)
        self.stepper.is_steady = lambda: self.stepper.steady
        self.stepper.make_steady = lambda: setattr(self.stepper, "steady", True)
        self.stepper.undo_make_steady = lambda: setattr(self.stepper, "steady", False)

    def replace_meshes(self):
        handle = self._paper_mesh_template
        template = LifecycleTemplate(self, handle.remesher)
        handle.effective = template
        for name, mesh in list(self._meshdict.items()):
            self._meshdict[name] = LifecycleMesh(self, name, mesh.eqtree, template)
        self._interfacemeshes = [LifecycleMesh(self, m.name, m.eqtree) for m in self._interfacemeshes]
        self._domains_remesh_on_inversion.add(template)

    def __enter__(self):
        self.events.append("enter")
        return self

    def __exit__(self, *args):
        self.events.append("cleanup")

    def set_output_directory(self, path):
        self.output = Path(path)
        self.output.mkdir(parents=True)

    def set_linear_solver(self, value):
        assert value == "superlu"

    def set_c_compiler(self, value):
        assert value == "system"

    def initialise(self):
        self.events.append("initialise")

    def is_distributed(self):
        return False

    def is_normal_mode_stability_set_up(self):
        return False

    def get_bifurcation_tracking_mode(self):
        return ""

    def ntime_stepper(self):
        return 1

    def time_stepper_pt(self, index):
        assert index == 0
        return self.stepper

    def get_global_parameter_names(self):
        return list(self.parameters)

    def actions_after_change_in_global_parameter(self, name):
        assert name == "Ca_in" and self.case["physics"]["ca_in"] == self.parameters[name].value
        self.events.append("notify")

    def actions_before_stationary_solve(self, force_reassign_eqs=False):
        assert force_reassign_eqs is False
        self.events.append("native_prepare")
        # This simulates the actual native hook's permitted marker transition.
        self._last_bc_setting = "stationary"

    def _snapshot_state(self):
        assert self.eigen_data_in_states is True
        self.events.append("snapshot")
        block = action.struct.pack("<q", len(self.parameters))
        for name, param in sorted(self.parameters.items()):
            block += action.struct.pack("<q", len(name)) + name.encode() + action.struct.pack("<d", param.value)
        return self.history + block + action.runner._bc_cache_trailer(self._last_bc_setting)

    def load_state(self, *args, **kwargs):
        self.events.append("load")
        exchange = kwargs.get("additional_info", {}).get("exchange_msh_file", {})
        if exchange:
            self.mesh_path = Path(next(iter(exchange.values())))
        elif args and isinstance(args[0], str):
            path = Path(args[0])
            self.mesh_path = path.parent / action.runner.state_mesh_references(path)[0]
        self.replace_meshes()

    def save_state(self, filename, **kwargs):
        import os

        path = Path(filename)
        path.write_bytes(dump_header(os.path.relpath(self.mesh_path, path.parent), self._last_bc_setting))

    def get_current_pinned_values(self, with_positions):
        assert with_positions is True
        return [0.0]

    def _restore_state(self, raw):
        # Restore the native data by the actual pinned suffix shape. The case
        # must already be the parent before this load and BC reconstruction.
        marker = action.runner.snapshot_bc_cache_signature(raw)["bc_cache_marker"]
        size = 8 + sum(8 + len(name) + 8 for name in self.parameters)
        start = len(raw) - len(action.runner._bc_cache_trailer(marker)) - size
        cursor = start + 8
        restored = {}
        for _ in self.parameters:
            length = action.struct.unpack_from("<q", raw, cursor)[0]
            cursor += 8
            name = raw[cursor:cursor + length].decode()
            cursor += length
            restored[name] = action.struct.unpack_from("<d", raw, cursor)[0]
            cursor += 8
        assert self.case["physics"]["ca_in"] == restored["Ca_in"]
        self.load_state()
        self._last_bc_setting = marker
        for name, value in restored.items():
            self.parameters[name].value = value
        self.history = raw[:start]
        self._first_step = self._taken_already_an_unsteady_step = True
        self._last_step_was_stationary = False
        self.stepper.make_steady()

    def invalidate_cached_mesh_data(self):
        self.events.append("invalidate")

    def steady_newton_solve(self, spatial_adapt):
        assert spatial_adapt == 0
        for hook in self._hooks:
            hook.actions_before_newton_solve()
            hook.actions_after_newton_step()
            hook.actions_after_newton_solve()

    def solve(self, **kwargs):
        self.max_newton_iterations = kwargs["max_newton_iterations"]
        self.steady_newton_solve(0)

    def force_remesh(self):
        self.replace_meshes()
        return True


def lifecycle_signature(p):
    return {"parameters": {name: value.value for name, value in p.parameters.items()},
        "layout": {"dof_names": ["liquid/velocity_y", "globals/U"]},
        "time": 0, "bc_cache_marker": p._last_bc_setting,
        "serialized_state": {"payload_sha256": action.hashlib.sha256(p.history).hexdigest()},
        "arrays": {"pins": 1}, "volume": 1, "frame_speed": 0.03}


def test_lifecycle_real_assignment_prepare_snapshot_and_full_rollback(contract, monkeypatch):
    p = LifecycleProblem(contract.case)
    p._last_bc_setting = "init"
    backend = action.NativeBackend()
    monkeypatch.setattr(action.model, "_stationary_state_signature", lambda value, az: lifecycle_signature(value))
    before = backend.snapshot(p)
    child = copy.deepcopy(contract.case)
    child["physics"]["ca_in"] = 0.018
    receipt = backend.assign_ca(p, child)
    assert receipt["verified"] is True
    assert p.events.index("notify") < p.events.index("native_prepare")
    assert p.eigen_data_in_states is False and p._last_bc_setting == "stationary"
    backend.restore(p, before)
    assert p.case == contract.case and p._last_bc_setting == "init"
    assert (p._first_step, p._taken_already_an_unsteady_step, p._last_step_was_stationary) == (True, False, True)
    assert p.stepper.is_steady() is False
    assert backend.snapshot(p)["native"] == before["native"]


@pytest.mark.parametrize("mutation", ["none", "frozen", "names", "eqtree", "inversion", "template"])
def test_lifecycle_owned_mesh_replacements_and_refusals(contract, mutation):
    from types import SimpleNamespace

    p = LifecycleProblem(contract.case)
    guard = action.NativeGuard(p, SimpleNamespace(debit=lambda *a: None), signature=lifecycle_signature)
    old_inv = set(p._domains_remesh_on_inversion)
    if mutation == "frozen":
        p.replace_meshes()
        with pytest.raises(ValueError):
            guard.check()
        return
    def load():
        p.replace_meshes()
        if mutation == "names":
            p._meshdict["alien"] = p._meshdict.pop("liquid")
        elif mutation == "eqtree":
            p._meshdict["liquid"].eqtree = object()
        elif mutation == "inversion":
            p._domains_remesh_on_inversion.clear()
        elif mutation == "template":
            p._paper_mesh_template.effective.remesher = object()
    if mutation == "none":
        with guard.scope("load"):
            guard.call("load_state", load, (), {})
        guard.check()
        assert old_inv.issubset(p._domains_remesh_on_inversion)
        assert guard.phase["mesh_transitions"][0]["before"] is not None
        assert guard.phase["mesh_transitions"][0]["after"] is not None
    else:
        with pytest.raises(ValueError), guard.scope("load"):
            guard.call("load_state", load, (), {})


def test_lifecycle_default_session_owned_load_actual_helper_and_cleanup(contract, monkeypatch):
    from types import SimpleNamespace

    from runners.extract_paper_port import preserving_context

    backend = action.NativeBackend()
    made = []
    def build(case, **kwargs):
        assert case == contract.case
        p = LifecycleProblem(case)
        p._last_bc_setting = "init"
        made.append(p)
        return p
    monkeypatch.setattr(action.model, "build_problem", build)
    monkeypatch.setattr(backend, "dependencies", lambda: ((0, LifecycleProblem), preserving_context))
    monkeypatch.setattr(action.model, "_stationary_state_signature", lambda p, az: lifecycle_signature(p))
    d = checked(contract)
    monkeypatch.setattr(action.model, "stationary_layout", lambda p, az: d["parent"]["signature"]["layout"])
    monkeypatch.setattr(action.model, "_stationary_residual", lambda p: 0.0)
    helper = source_polish()
    monkeypatch.setattr(action.model, "polish_confined_state", helper)
    output = Path(d["policy"]["output"])
    action.runner.append_progress(output, {"event": "software_session_start"}, first=True)
    debits = []
    with backend.session(d, output, SimpleNamespace(debit=lambda *args: debits.append(args))) as p:  # noqa: SIM117 - close guards before native context cleanup.
        with backend.guards(p, None) as phase:
            backend.load(p, d, output)  # Actual unchanged loader body, native primitives doubled.
            receipt = action.shared.read_object(output / "restart-load.json")
            assert receipt["snapshot_restore"]["verified"] is True
            assert (output / "owned-inputs/state.dump").read_bytes() == Path(d["parent"]["restart"]["state"]["path"]).read_bytes()
            snapshot = backend.snapshot(p)
            backend.assign_ca(p, d["case"])
            phase["polish"] = True
            result = helper(p, d["case"], output, "actual-helper")
            phase["polish"] = False
            assert result["updates_total"] == 1 and p._hooks[-1].active is False
            backend.restore(p, snapshot)
            assert p.case == d["parent"]["case"]
    assert made[0].events[-1] == "cleanup"
    assert debits.count(("native_solve_entries",)) == 2
    assert debits.count(("restore",)) >= 2 and debits.count(("load_state",)) >= 3


def source_checkpoint(copy_state_file):
    import inspect

    tree = ast.parse(inspect.getsource(action.model._checkpoint_stationary_state))
    tree.body[0].body = [node for node in tree.body[0].body if not (
        isinstance(node, ast.ImportFrom) and node.module == "pyoomph.output.states")]
    namespace = {**vars(action.model), "copy_state_file": copy_state_file}
    exec(compile(ast.fix_missing_locations(tree), "immutable-checkpoint-seam", "exec"), namespace)  # noqa: S102 - trusted helper with native copier replaced.
    return namespace["_checkpoint_stationary_state"]


def test_lifecycle_actual_checkpoint_roundtrip_owns_mesh_replacement(contract, monkeypatch):
    from types import SimpleNamespace

    from runners.extract_paper_port import preserving_context

    d = checked(contract)
    output = Path(d["policy"]["output"])
    action.runner.append_progress(output, {"event": "software_checkpoint_start"}, first=True)
    write(output / "run-manifest.json", {"case_sha256": d["policy"]["case"]["sha256"]})
    monkeypatch.setattr(action.model, "build_problem", lambda case, **kwargs: LifecycleProblem(case))
    backend = action.NativeBackend()
    monkeypatch.setattr(backend, "dependencies", lambda: ((0, LifecycleProblem), preserving_context))
    monkeypatch.setattr(action.model, "_stationary_state_signature", lambda p, az: lifecycle_signature(p))
    monkeypatch.setattr(action.model, "stationary_layout", lambda p, az: lifecycle_signature(p)["layout"])
    monkeypatch.setattr(action.model, "_stationary_residual", lambda p: 0.0)
    def copier(source, destination, copy_mesh_files):
        assert copy_mesh_files is True
        source, destination = Path(source), Path(destination)
        mesh = source.parent / action.runner.state_mesh_references(source)[0]
        (destination.parent / "mesh.msh").write_bytes(mesh.read_bytes())
        destination.write_bytes(dump_header("mesh.msh", action.runner.state_bc_cache_marker(source)))
    helper = source_checkpoint(copier)
    monkeypatch.setattr(action.model, "_checkpoint_stationary_state", helper)
    debits = []
    with backend.session(d, output, SimpleNamespace(debit=lambda *args: debits.append(args))) as p:  # noqa: SIM117 - close guards before native context cleanup.
        with backend.guards(p, None) as phase:
            p.mesh_path = output / "owned.msh"
            p.mesh_path.write_bytes(b"SOFTWARE MESH")
            backend.assign_ca(p, d["case"])
            packet = backend.checkpoint(p, d, output)
            receipt = action.shared.read_object(output / packet["resume_packet"])
            assert receipt["roundtrip"]["snapshot_restore"]["verified"] is True
            assert len(phase["mesh_transitions"]) == 2
            assert all(item["before"] is not None and item["after"] is not None
                       for item in phase["mesh_transitions"])
    assert ("save_state",) in debits and ("load_state",) in debits


def test_lifecycle_inversion_retries_debit_each_stationary_entry(contract):
    from types import SimpleNamespace

    p = LifecycleProblem(contract.case)
    def solve(**kwargs):
        p.max_newton_iterations = kwargs["max_newton_iterations"]
        for _ in range(2):
            p.steady_newton_solve(0)
        p.force_remesh()
    p.solve = solve
    debits = []
    with action.native_guards(p, SimpleNamespace(debit=lambda *args: debits.append(args))) as phase:
        phase["polish"] = True
        p.solve(max_newton_iterations=2, do_not_set_IC=True)
        phase["polish"] = False
    assert phase["solve_calls"] == 1 and phase["stationary_entry_wrappers"] == 2
    assert debits.count(("native_solve_entries",)) == 3
    assert debits.count(("newton_allowance", 2)) == 2
    assert debits.count(("remesh_attempts",)) == 1
    assert phase["completed_remeshes"] == 1


@pytest.mark.parametrize("fault", ["constructor", "foreign", "time", "adaptive"])
def test_lifecycle_unowned_or_nonstationary_entry_refused(contract, fault):
    from types import SimpleNamespace

    if fault in {"constructor", "foreign"}:
        with action.native_class_guards(LifecycleProblem) as active:
            p = LifecycleProblem(contract.case)
            if fault == "foreign":
                active[0] = action.NativeGuard(LifecycleProblem(contract.case), SimpleNamespace(debit=lambda *a: None))
            with pytest.raises(ValueError, match="outside owned session"):
                p.initialise()
    else:
        p = LifecycleProblem(contract.case)
        with pytest.raises(ValueError), action.native_guards(p, SimpleNamespace(debit=lambda *a: None)) as phase:
            phase["polish"] = True
            extra = {"timestep": 0.1} if fault == "time" else {"spatial_adapt": 1}
            p.solve(max_newton_iterations=2, do_not_set_IC=True, **extra)


@pytest.mark.parametrize("fault", ["history", "parameter", "notify", "BC"])
def test_lifecycle_assignment_failures_restore_exact_parent(contract, monkeypatch, fault):
    p = LifecycleProblem(contract.case)
    backend = action.NativeBackend()
    monkeypatch.setattr(action.model, "_stationary_state_signature", lambda value, az: lifecycle_signature(value))
    snapshot = backend.snapshot(p)
    child = copy.deepcopy(contract.case)
    child["physics"]["ca_in"] = 0.018
    original = p.actions_after_change_in_global_parameter
    def notify(name):
        original(name)
        if fault == "history":
            p.history += b"CORRUPT"
        elif fault == "parameter":
            p.parameters["Bo"].value += 1
        elif fault == "notify":
            raise RuntimeError("notification failed")
        else:
            p.actions_before_stationary_solve = lambda **kwargs: setattr(p, "history", b"BAD BC")
    p.actions_after_change_in_global_parameter = notify
    with pytest.raises((ValueError, RuntimeError)):
        backend.assign_ca(p, child)
    backend.restore(p, snapshot)
    assert backend.snapshot(p)["native"] == snapshot["native"]


def test_prospective_admission_mismatch_refuses_before_construction(contract, monkeypatch):
    f, backend = contract, Backend()
    mock_polish(backend, monkeypatch)
    bound = admission(f)
    obj = action.read_bound(bound)
    obj["policy"]["sha256"] = "0" * 64
    bound = write(Path(bound["path"]), obj)
    with pytest.raises(ValueError, match="prospective admission"):
        execute_step(checked(f), bound, backend=backend)
    assert not backend.calls
    assert not list(f.ledger.joinpath("grants").iterdir())


def test_native_source_has_no_marker_or_registry_rewrite():
    tree = ast.parse((action.ROOT / action.DRIVER).read_text())
    protected = {"_last_bc_setting", "_hooks", "_domains_remesh_on_inversion", "_meshdict",
                 "_meshtemplate_list", "_interfacemeshes"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)):
            assert node.attr not in protected
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            assert node.func.attr not in {"solve_eigenproblem", "arclength_continuation",
                "activate_bifurcation_tracking", "shift_time_values", "assemble_eigenproblem_matrices"}


@pytest.mark.parametrize("fault", ["incomplete", "negative", "checkpoint", "history"])
def test_whole_future_grant_is_required_before_claim(contract, fault):
    f = contract
    if fault == "incomplete":
        f.grant["remaining_new_allowances"].pop()
    elif fault == "negative":
        f.grant["remaining_new_allowances"][1]["remesh_attempts"] = -1
    elif fault == "checkpoint":
        f.grant["remaining_new_allowances"][1]["checkpoint_calls"] = 2
    else:
        f.grant["historical_totals"]["actual_updates"] = 0
    f.step_policy["budget"] = write(f.meta / "ca-grant.json", f.grant)
    f.step_record = write(f.meta / "policy-0.json", f.step_policy)
    with pytest.raises(ValueError):
        checked(f)
    assert not list(f.ledger.joinpath("grants").iterdir())


@pytest.mark.parametrize("fault", ["extra_solve", "extra_remesh"])
def test_supplied_finite_grant_blocks_extra_entries(contract, monkeypatch, fault):
    f, backend = contract, Backend(fault)
    mock_polish(backend, monkeypatch)
    d = checked(f)
    with pytest.raises(ValueError, match="allowance exhausted|undeclared/exhausted remesh"):
        execute_step(d, admission(f), backend=backend)
    assert "rollback" in backend.calls
    assert backend.problem.sig == d["parent"]["signature"]
    assert (f.ledger / "grants" / (f.grant["grant_id"] + ".json")).is_file()


def test_replay_refused_after_disposable_output_is_moved(contract, monkeypatch):
    f, backend = contract, Backend()
    mock_polish(backend, monkeypatch)
    execute_step(checked(f), admission(f), backend=backend)
    output = Path(f.step_policy["output"])
    output.rename(output.with_name("retained-runtime"))
    output.mkdir()
    f.step_policy["output_identity"]["directory"] = action.shared.directory_identity(output, timestamps=True)
    f.step_record = write(f.meta / "policy-0.json", f.step_policy)
    fresh = Backend(); mock_polish(fresh, monkeypatch)
    with pytest.raises(ValueError, match="replay"):
        execute_step(checked(f), admission(f), backend=fresh)
    assert fresh.calls == []


def test_crash_after_first_claim_stays_spent(contract, monkeypatch):
    f, backend = contract, Backend()
    mock_polish(backend, monkeypatch)
    original = action.shared.exclusive

    def crash(path, value):
        if Path(path) == f.ledger / "actions" / (f.path["path_id"] + ".json"):
            raise OSError("software crash after primary whole-grant claim")
        return original(path, value)

    monkeypatch.setattr(action.shared, "exclusive", crash)
    with pytest.raises(OSError, match="primary whole-grant claim"):
        execute_step(checked(f), admission(f), backend=backend)
    assert not backend.calls
    slot = f.ledger / "grants" / (f.grant["grant_id"] + ".json")
    assert slot.is_file()
    assert action.shared.read_object(slot)["refunds"] is False
    with pytest.raises(ValueError, match="replay"):
        action.shared.ensure_unused(f.ledger, f.path["path_id"], f.grant["grant_id"])


@pytest.mark.parametrize("fault", ["wrong_case", "wrong_out", "missing_admission"])
def test_cli_selectors_and_prospective_admission(contract, fault):
    f = contract
    argv = [f.step_policy["case"]["path"], "--out", f.step_policy["output"],
        "--policy", f.step_record["path"], "--policy-sha256", f.step_record["sha256"]]
    if fault == "wrong_case":
        argv[0] = str(f.summary_path)
    elif fault == "wrong_out":
        argv[2] = str(f.meta)
    argv.append("--execute" if fault == "missing_admission" else "--check")
    assert action.main(argv) == 2
    assert not list(f.ledger.joinpath("grants").iterdir())


@pytest.mark.parametrize("kind", ["action0", "action1", "grant1", "embedded", "path", "grant"])
def test_review_replay_precheck_has_no_new_writes(contract, kind):
    f = contract
    d = checked(f)
    index = 1 if kind in {"action1", "grant1"} else 0
    action_id = f.path["action_ids"][index]
    grant_id = f.grant["grant_id"] + f".step-{index}"
    if kind == "path":
        action_id = f.path["path_id"]
    if kind == "grant":
        grant_id = f.grant["grant_id"]
    claim = {"schema": action.shared.SCHEMA + "/claim", "action_id": action_id, "grant_id": grant_id}
    if kind.startswith("action") or kind == "path":
        destination = f.ledger / "actions" / (action_id + ".json")
    else:
        destination = f.ledger / "grants" / (("other" if kind == "embedded" else grant_id) + ".json")
    write(destination, claim)
    before = action.final.tree_inventory(f.work)
    with pytest.raises(ValueError, match="replay"):
        checked(f)
    with pytest.raises(ValueError, match="replay"):
        action.Budget(d).claim()
    assert action.final.tree_inventory(f.work) == before


def test_review_replay_race_refuses_before_runtime_claim(contract, monkeypatch):
    f, backend = contract, Backend()
    d = checked(f)
    def clash():
        write(f.ledger / "actions" / (f.path["action_ids"][1] + ".json"), {"known_clash": True})
    monkeypatch.setattr(backend, "require_supported", clash)
    with pytest.raises(ValueError, match="replay"):
        execute_step(d, admission(f), backend=backend)
    assert list(Path(d["policy"]["output"]).iterdir()) == []
    assert list((f.ledger / "grants").iterdir()) == []


def test_review_post_restore_cold_pair_and_raw_warm_diagnostic(contract, monkeypatch):
    f, backend = contract, Backend()
    mock_polish(backend, monkeypatch)
    checkpoint = backend.checkpoint
    def changed_residual(p, d, output):
        p.metrics["stationary_residual_linf"] += 1e-15
        return checkpoint(p, d, output)
    monkeypatch.setattr(backend, "checkpoint", changed_residual)
    result = execute_step(checked(f), admission(f), backend=backend)
    assert result["pre_checkpoint_measures"] != result["measurements"][0]
    assert result["measurements"][0] == result["measurements"][1] == result["cold_session"]["measurements"]
    assert result["before"] == result["cold_session"]["before"]
    assert result["after"] == result["cold_session"]["after"]
    for role in ("bool", "signature", "scalars"):
        bad = copy.deepcopy(result)
        if role == "bool":
            bad["cold_session"] = True
        elif role == "signature":
            bad["cold_session"]["after"]["arrays"]["free_dofs"]["sha256"] = "0" * 64
        else:
            bad["cold_session"]["measurements"]["frame_speed"] += 1e-5
        with pytest.raises(ValueError):
            action.validate_measurement_proof(bad, result["producer_restart"], result, checked_case(f), ordinary=False)


def checked_case(f):
    return action.read_bound(f.step_policy["case"])


def test_review_primary_error_survives_refused_rollback(contract, monkeypatch):
    f, backend = contract, Backend()
    def polish(*args, **kwargs):
        raise RuntimeError("ORIGINAL POLISH FAILURE")
    def rollback(*args):
        raise ValueError("allowance exhausted during rollback")
    monkeypatch.setattr(action.model, "polish_confined_state", polish)
    monkeypatch.setattr(backend, "restore", rollback)
    with pytest.raises(RuntimeError, match="ORIGINAL POLISH FAILURE") as caught:
        execute_step(checked(f), admission(f), backend=backend)
    assert "rollback unverified" in " ".join(caught.value.__notes__)
    failure = action.shared.read_object(Path(f.step_policy["output"]) / "ca-step-failure.json")
    assert "ORIGINAL POLISH FAILURE" in failure["error"]
    assert "allowance exhausted" in " ".join(failure["error_notes"])


@pytest.mark.parametrize("foreign", [False, True])
def test_review_failed_mesh_transition_keeps_primary_and_hard_anchors(contract, foreign):
    from types import SimpleNamespace

    p = LifecycleProblem(contract.case)
    guard = action.NativeGuard(p, SimpleNamespace(debit=lambda *a: None), signature=lifecycle_signature)
    original_inv = set(p._domains_remesh_on_inversion)
    def failed_load():
        p.replace_meshes()
        if foreign:
            p._meshdict["liquid"].eqtree = object()
        raise RuntimeError("ORIGINAL LOAD FAILURE")
    with pytest.raises(RuntimeError, match="ORIGINAL LOAD FAILURE") as caught, guard.scope("load"):
        guard.call("load_state", failed_load, (), {})
    assert original_inv.issubset(p._domains_remesh_on_inversion)
    if foreign:
        assert "ownership refresh unverified" in " ".join(caught.value.__notes__)
        with pytest.raises(ValueError, match="ownership unverified"):
            guard.check()
    else:
        guard.check()
        assert guard.phase["mesh_transitions"][-1]["ownership_refreshed"] is True


@pytest.mark.parametrize("fault", ["path", "case", "identity"])
def test_review_child_consumption_crosslinks(contract, monkeypatch, fault):
    f, first = contract, Backend()
    mock_polish(first, monkeypatch)
    result = execute_step(checked(f), admission(f), backend=first)
    first_record = child_record(f, f.step_policy, result, "first-review")
    policy, record2 = make_policy(f, 1, first_record)
    second = Backend(); mock_polish(second, monkeypatch)
    d2 = action.prepare_step(record2, component=f.component, environment=f.environment)
    result2 = execute_step(d2, admission(f, policy, record2), backend=second)
    second_record = child_record(f, policy, result2, "second-review")
    real_admit = action.admit_parent
    previous = real_admit(first_record, component=f.component, environment=f.environment)
    if fault in {"path", "case"}:
        previous = copy.deepcopy(previous)
        if fault == "path":
            previous["summary"]["ca_lineage"]["path"] = f.parent_record
        else:
            previous["parent"]["case"] = f.case_record
        def recurse(record, **kwargs):
            return previous if record == first_record else real_admit(record, **kwargs)
        monkeypatch.setattr(action, "admit_parent", recurse)
    else:
        strict = action.strict_consumption
        def consume(*args):
            value = copy.deepcopy(strict(*args))
            value["output"]["identity_before"]["inode"] += 1
            return value
        monkeypatch.setattr(action, "strict_consumption", consume)
    with pytest.raises(ValueError, match="successor|custody"):
        real_admit(second_record, component=f.component, environment=f.environment)


def test_review_fixed_success_accounting_actual_helper_counter(contract, monkeypatch):
    """Count the fixed success sequence with real helper bodies, no native API.

    Native serialization/residual/steady primitives are explicit doubles; the
    loader, BC preparation, polish and checkpoint control flow is unchanged.
    """
    import io
    from collections import Counter
    from types import SimpleNamespace

    from runners.extract_paper_port import preserving_context

    d = checked(contract)
    class CountedProblem(LifecycleProblem):
        def _snapshot_state(self):
            raw = super()._snapshot_state()
            self.save_state(io.BytesIO(), quiet=True)
            return raw

        def save_state(self, destination, **kwargs):
            if hasattr(destination, "write"):
                destination.write(b"SOFTWARE STREAM")
            else:
                super().save_state(destination, **kwargs)

        def get_residuals(self):
            return [0.0]

        def solve(self, **kwargs):
            self.max_newton_iterations = kwargs["max_newton_iterations"]
            if self._domains_remesh_on_inversion:
                self._snapshot_state()  # a186 _solve_with_inversion_remesh:4088.
            self.steady_newton_solve(0)
    made = []
    def build(case, **kwargs):
        p = CountedProblem(case)
        p._last_bc_setting = "init" if not made else "stationary"
        made.append(p)
        return p
    def signature(p, az=False):
        eigen = p.eigen_data_in_states
        try:
            p.eigen_data_in_states = True
            p._snapshot_state()
        finally:
            p.eigen_data_in_states = eigen
        return {**lifecycle_signature(p), "layout": d["parent"]["signature"]["layout"]}
    def residual(p):
        p.get_residuals()
        return 0.0
    monkeypatch.setattr(action.model, "build_problem", build)
    monkeypatch.setattr(action.model, "_stationary_state_signature", signature)
    monkeypatch.setattr(action.model, "stationary_layout", lambda p, az: d["parent"]["signature"]["layout"])
    monkeypatch.setattr(action.model, "_stationary_residual", residual)
    polish = source_polish()
    polish.__globals__["_stationary_residual"] = residual
    monkeypatch.setattr(action.model, "polish_confined_state", polish)
    def copier(source, destination, copy_mesh_files):
        source, destination = Path(source), Path(destination)
        mesh = source.parent / action.runner.state_mesh_references(source)[0]
        (destination.parent / "mesh.msh").write_bytes(mesh.read_bytes())
        destination.write_bytes(dump_header("mesh.msh", action.runner.state_bc_cache_marker(source)))
    monkeypatch.setattr(action.model, "_checkpoint_stationary_state", source_checkpoint(copier))
    backend = action.NativeBackend()
    monkeypatch.setattr(backend, "dependencies", lambda: ((0, CountedProblem), preserving_context))
    used = Counter()
    def debit(operation, units=1):
        used[operation] += units
    budget = SimpleNamespace(debit=debit)
    output = Path(d["policy"]["output"])
    write(output / "run-manifest.json", {"case_sha256": d["policy"]["case"]["sha256"]})
    action.runner.append_progress(output, {"event": "software_accounting_witness"}, first=True)
    def measure(p):
        debit("measure_calls")
        residual(p)
    with backend.session(d, output, budget) as p:  # noqa: SIM117 - guard scope closes before context cleanup.
        with backend.guards(p, budget) as phase:
            backend.load(p, d, output)
            backend.signature(p); measure(p); backend.signature(p)
            backend.snapshot(p)
            backend.assign_ca(p, d["case"])
            backend.signature(p)
            phase["polish"] = True
            polish(p, d["case"], output, "counter")
            phase["polish"] = False
            measure(p); backend.signature(p)
            debit("checkpoint_calls")
            packet = backend.checkpoint(p, d, output)
            measure(p); backend.signature(p)
    packet_path = output / packet["resume_packet"]
    restart = action.shared.read_object(packet_path)
    restart["packet"] = record(packet_path)
    restart["mesh_exchange"] = {item["stored_path"]: item["path"] for item in restart["meshes"]}
    cold_d = {**d, "parent": {**d["parent"], "case": d["case"], "restart": restart}}
    cold = output / "cold"
    cold.mkdir()
    action.runner.append_progress(cold, {"event": "software_cold_witness"}, first=True)
    with backend.session(cold_d, cold, budget) as p:  # noqa: SIM117 - guard scope closes before context cleanup.
        with backend.guards(p, budget):
            backend.load(p, cold_d, cold)
            backend.signature(p); measure(p); backend.signature(p)
    expected = action.lifecycle_minima(d["case"])
    assert dict(used) == {key: value for key, value in expected.items() if value}
