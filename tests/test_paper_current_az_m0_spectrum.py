"""Synthetic typed AZ-child consumer tests; no native Problem is imported."""
from __future__ import annotations

import copy
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from test_paper_current_az_ca_step import contract as az_contract, sync as sync_az
from test_paper_current_az_ca_step_execution import Backend as AZDouble, child_evidence
from test_paper_current_az_ca_step import admitted as az_admitted, checked as az_checked, command as az_command
from test_paper_current_m0_spectrum import descriptor, sample_base_arrays
from test_paper_stationary_reconstruction import NATIVE_GUARD, write

from runners import paper_current_az_ca_step as az
from runners import paper_current_az_m0_spectrum as action
from runners import paper_current_m0_spectrum as original

REAL_SOURCE_CONTRACT = action.source_contract


@pytest.fixture(autouse=True)
def no_native_imports():
    assert NATIVE_GUARD.attempts == []
    yield
    assert NATIVE_GUARD.attempts == []
    assert not [name for name in sys.modules if name.startswith(("pyoomph", "_pyoomph", "gmsh", "mpi4py"))]


class ConsistentAZDouble(AZDouble):
    def solve_child(self, problem, d):
        super().solve_child(problem, d)
        # The synthetic child uses the independently specified twelve-value
        # array, rather than the producer double's deliberately opaque digest.
        problem.state["arrays"]["free_dofs"] = original.array_fingerprint(sample_base_arrays()["base_free_dofs"])


def sync_child(f):
    result_record = write(f.output / "az-ca-child.json", f.child_result)
    wait_record = write(f.meta / "child-wait.json", f.child_wait)
    ack = {"kind": az.KIND, "policy": f.az_policy_record, "state": f.child_result["state"],
           "result": result_record, "publication_receipt": f.child_result["publication_receipt"],
           "native_qualified": True, "acceptance_requires_process_exit_zero": True}
    stdout = f.meta / "child.stdout"
    stdout.write_text(json.dumps(ack) + "\n")
    cli_record = write(f.meta / "child-cli.json", {"schema": az.SCHEMA + "/producer-cli",
        "stdout": action.q.record(stdout), "ack": ack})
    f.child_root.update(result_record=result_record, native_wait=wait_record,
        qualified_current_state=f.child_result["state"], qualified_companions=f.child_result["companions"],
        publication_ack=ack)
    evidence = {"schema": az.SCHEMA + "/child-parent",
        "root_qualification": write(f.meta / "child-root.json", f.child_root),
        "result": result_record, "policy": f.az_policy_record, "native_wait": wait_record, "cli": cli_record}
    f.child_parent = write(f.meta / "typed-child.json", {"schema": az.SCHEMA + "/parent",
        "kind": "az_ca_child", "case": f.az_case_record,
        "evidence": write(f.meta / "child-evidence.json", evidence)})
    return f.child_parent


@pytest.fixture
def child(tmp_path, monkeypatch):
    f = az_contract.__wrapped__(tmp_path, monkeypatch)
    f.component.update(head=action.PRODUCER, commit=action.PRODUCER)
    f.policy["source_commit"] = action.PRODUCER
    sync_az(f)
    d, admission = az_checked(f), az_admitted(f)
    monkeypatch.setattr(az.q.runner, "state_mesh_references", lambda _: ["owned-inputs/template.msh"])
    f.child_result, _backend = az.execute(d, admission, command=az_command(f, admission), backend=ConsistentAZDouble(f)), None
    f.child_result = copy.deepcopy(f.child_result)
    _evidence, root, _ack = child_evidence(f, f.child_result)
    f.child_root = {**root, "ordinary_parent_eligible": False}
    f.child_wait = {"pid": 456, "waited_pid": 456, "exitcode": 0, "wait_status": 0}
    f.az_policy_record, f.az_case_record = f.policy_record, f.policy["case"]
    sync_child(f)
    return f


def test_real_combined_AZ_predicate_accepts_child_without_relabelling(child):
    parent = action.parent_contract(child.child_parent, child.az_case_record, child.case)
    assert parent["root"]["status"] == "CURRENT_AZ_CA_CHILD_WARM_COLD_QUALIFIED"
    assert parent["root"]["source_commit"] == action.PRODUCER
    assert parent["root"]["ordinary_parent_eligible"] is False
    assert parent["current_exchange"] == {"owned-inputs/template.msh": parent["companions"]["msh"]["path"]}
    assert parent["state"] == child.child_result["state"]
    assert parent["baseline"] == child.child_result["checks"][0]["state"]


def test_original_reconstruction_entry_still_refuses_the_new_parent(child):
    with pytest.raises(ValueError):
        original.parent_contract(child.child_parent, child.az_case_record, child.case)


@pytest.mark.parametrize("kind", ["initial_reconstruction", "ordinary_restart", "unknown"])
def test_non_child_kind_is_refused_before_other_predicates(child, kind):
    value = action.read(child.child_parent)
    value["kind"] = kind
    record = write(child.meta / "wrong-kind.json", value)
    with pytest.raises(ValueError, match="requires a typed qualified AZ Ca-child"):
        action.parent_contract(record, child.az_case_record, child.case)


@pytest.mark.parametrize("ca", [0, 0.00381, True, float("nan")])
def test_negative_case_boundary_is_explicit(child, ca):
    case = copy.deepcopy(child.case)
    case["physics"]["ca_in"] = ca
    with pytest.raises(ValueError, match="negative imposed Ca only"):
        action.parent_contract(child.child_parent, child.az_case_record, case)


def test_case_record_identity_is_not_inferred_from_filename(child):
    with pytest.raises(ValueError, match="case identity differ"):
        action.parent_contract(child.child_parent, {**child.az_case_record, "sha256": "0" * 64}, child.case)


@pytest.mark.parametrize("fault,message", [
    ("exit", "source, own case, actual exit or publication evidence differs"),
    ("ordinary", "special-parent scope differs"),
    ("warmcold", "qualified AZ child parent predicate missing: all5pass_warm_and_cold"),
    ("producer", "source, own case, actual exit or publication evidence differs"),
    ("exchange", "current-stream exchange differs"),
    ("stored_path", "current-stream exchange differs"),
])
def test_combined_child_qualification_remains_required(child, fault, message):
    f = child
    if fault == "exit":
        f.child_wait["exitcode"] = 2
    elif fault == "ordinary":
        f.child_root["ordinary_parent_eligible"] = True
    elif fault == "warmcold":
        f.child_root["all5pass_warm_and_cold"] = False
    elif fault == "producer":
        f.child_root["source_commit"] = "b" * 40
    else:
        companions = copy.deepcopy(f.child_result["companions"])
        if fault == "exchange":
            companions["exchange"] = {"other.msh": companions["msh"]["path"]}
        else:
            companions["stored_path"] = "other.msh"
        f.child_result["companions"] = companions
        f.child_result["candidate"]["companions"] = companions
    sync_child(f)
    with pytest.raises(ValueError, match=message):
        action.parent_contract(f.child_parent, f.az_case_record, f.case)


def test_parent_metadata_check_does_not_open_binary_inputs(child, monkeypatch):
    bound = action.q.shared.bound
    def metadata_only(record):
        assert not record["path"].endswith((".dump", ".msh", ".geo_unrolled", ".stdout"))
        return bound(record)
    monkeypatch.setattr(action.q.shared, "bound", metadata_only)
    action.parent_contract(child.child_parent, child.az_case_record, child.case)


def fake_source(child, monkeypatch, fault=None):
    f = child
    component = {"head": "b" * 40, "commit": "b" * 40, "clean": True}
    monkeypatch.setattr(action.q.runner, "component_revision", lambda root=action.ROOT: component)
    policy = {"source_commit": component["head"], "driver_sha256": action.q.runner.sha256_file(action.ROOT / action.DRIVER),
        "pyoomph_commit": action.q.model.PYOOMPH_COMMIT,
        "native_core_sha256": f.environment["native_core"]["sha256"]}
    def git(root, *args):
        if args[0] == "merge-base":
            return None if fault == "ancestor" else b""
        if args[0] == "diff":
            names = sorted(action.PATHS)
            rows = ["A\t" + name for name in names]
            if fault == "modified": rows[0] = "M\t" + names[0]
            if fault == "extra": rows.append("A\tunrelated.py")
            if fault == "missing_driver": rows = [row for row in rows if row != "A\t" + action.DRIVER]
            if fault == "duplicate": rows.append(rows[0])
            return ("\n".join(rows) + "\n").encode()
        if args[0] == "show":
            commit, path = args[1].split(":", 1)
            committed = {"committed_driver": action.DRIVER, "committed_q": action.q.DRIVER,
                         "committed_original_m0": original.DRIVER}
            producer = {"producer_helper": az.DRIVER, "producer_q": action.q.DRIVER,
                        "producer_original_m0": original.DRIVER}
            if fault in committed and commit == component["head"] and path == committed[fault]: return b"different"
            if fault in producer and commit == action.PRODUCER and path == producer[fault]: return b"different"
            return (action.ROOT / path).read_bytes()
        raise AssertionError(args)
    monkeypatch.setattr(action.q.runner, "_git", git)
    return policy, component


def test_new_source_gate_accepts_only_its_explicit_additive_binding(child, monkeypatch):
    policy, component = fake_source(child, monkeypatch)
    REAL_SOURCE_CONTRACT(policy, component, child.environment)


@pytest.mark.parametrize("fault,message", [
    ("ancestor", "ancestry/difference is unestablished"),
    ("modified", "additive three-path descendant"), ("extra", "additive three-path descendant"),
    ("missing_driver", "additive three-path descendant"), ("duplicate", "additive three-path descendant"),
    ("committed_driver", "exact committed file"), ("committed_q", "exact committed file"),
    ("committed_original_m0", "exact committed file"),
    ("producer_helper", "qualified producer helper changed"),
    ("producer_q", "qualified producer helper changed"),
    ("producer_original_m0", "qualified producer helper changed"),
])
def test_new_source_gate_refuses_unqualified_variants(child, monkeypatch, fault, message):
    policy, component = fake_source(child, monkeypatch, fault)
    with pytest.raises(ValueError, match=message):
        REAL_SOURCE_CONTRACT(policy, component, child.environment)


def test_numerical_constants_and_kernel_contracts_are_retained():
    for name in ("CAPS", "SEARCH", "LIFECYCLE_MINIMA", "CACHES", "NONCLAIMS", "POLICY_KEYS"):
        assert getattr(action, name) == getattr(original, name)
    assert action.PRODUCER == "4a36d8c67b09a937020beb90ae726b1ad3e6e197"
    assert action.SCHEMA != original.SCHEMA


def test_copied_numerical_and_restoration_definitions_cannot_drift():
    def definitions(module):
        return {node.name: ast.dump(node, include_attributes=False)
                for node in ast.parse(Path(module.__file__).read_text()).body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    old, new = definitions(original), definitions(action)
    adapters = {"source_contract", "parent_contract", "protect_custody"}
    for name in old.keys() - adapters:
        assert new[name] == old[name], name


def test_AZ_custody_protects_child_ancestors_and_historical_inputs(child):
    parent = action.parent_contract(child.child_parent, child.az_case_record, child.case)
    safe = child.meta.parent.parent / "unrelated-consumer" / "attempts" / "new" / "runtime"
    action.protect_custody(safe, parent)
    protected = [child.meta.parent, child.output, child.output / "owned-inputs", child.parent,
                 child.producer_run, child.producer_output, child.producer_attempt,
                 child.producer_run / "records" / "new-records"]
    for directory in protected:
        with pytest.raises(ValueError, match="overlap"):
            action.protect_custody(directory / "m0-runtime", parent)
    assert not safe.exists()
    assert not list(child.producer_run.rglob("m0-*.spent*"))


def test_grandchild_custody_protects_the_immediate_AZ_ancestor(child, tmp_path, monkeypatch):
    f = child
    g = az_contract.__wrapped__(tmp_path / "grandchild", monkeypatch)
    g.component.update(head=action.PRODUCER, commit=action.PRODUCER)
    g.policy["source_commit"] = action.PRODUCER
    g.parent_case = copy.deepcopy(f.case)
    g.case = copy.deepcopy(f.case)
    g.case["case_id"] = "synthetic-az-grandchild-for-m0"
    g.case["physics"]["ca_in"] *= .99
    g.baseline = copy.deepcopy(f.child_result["checks"][0]["state"])
    g.parent_record = write(g.meta / "az-parent.json", {"schema": az.SCHEMA + "/parent",
        "kind": "az_ca_child", "case": f.az_case_record,
        "evidence": action.read(f.child_parent)["evidence"]})
    g.policy["parent"] = g.parent_record
    sync_az(g)
    d, admission = az_checked(g), az_admitted(g)
    result = az.execute(d, admission, command=az_command(g, admission), backend=ConsistentAZDouble(g))
    g.child_result = copy.deepcopy(result)
    _evidence, root, _ack = child_evidence(g, g.child_result)
    g.child_root = {**root, "ordinary_parent_eligible": False}
    g.child_wait = {"pid": 456, "waited_pid": 456, "exitcode": 0, "wait_status": 0}
    g.az_policy_record, g.az_case_record = g.policy_record, g.policy["case"]
    sync_child(g)
    parent = action.parent_contract(g.child_parent, g.az_case_record, g.case)
    assert len(parent["lineage"]) == 3
    for directory in (f.output, f.meta.parent, f.output / "owned-inputs", f.producer_run,
                      f.producer_output, f.parent, g.meta.parent):
        with pytest.raises(ValueError, match="overlap"):
            action.protect_custody(directory / "new-m0-runtime", parent)
    assert not list(f.meta.parent.rglob("m0-*.spent*"))


def test_independent_small_descriptor_keeps_global_feedback_and_frequency():
    A, M, values, vectors = descriptor()
    assert np.allclose(np.sort_complex(values), [-1-3j, -1+3j])
    proof = action.inspect_pencil(A, M, values, vectors, np.arange(4),
        ["liquid/velocity_phi", "gas/velocity_phi", "globals/U", "gas_volume/pressure"],
        {"globals/U": 2, "gas_volume/pressure": 3}, 1e-10)
    assert len(proof["roots"]) == 2 and all(x["accepted_current_pair"] for x in proof["roots"])
    assert proof["finite_spectrum_complete"] is proof["mode_shapes_qualified"] is False
