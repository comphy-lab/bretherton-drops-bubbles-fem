"""Synthetic software contracts; none of these records is native evidence."""

from __future__ import annotations

import copy
import importlib.abc
import json
import struct
import sys
from pathlib import Path

import pytest
from test_paper_final_state_admission import contract as final_fixture
from test_paper_same_bond_admission import record, write

from runners import paper_ca_step as action

REAL_RESTART = action.runner.validate_restart
REAL_ARTIFACTS = action.runner.verify_restart_artifacts
REAL_SOURCE = action.verify_source
REAL_QUALIFIER_SOURCE = action.qualifier_source


class DenyNative(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if any(part.startswith(("pyoomph", "_pyoomph", "gmsh")) for part in fullname.split(".")):
            self.attempts.append(fullname)
            raise ImportError("native import denied: " + fullname)


@pytest.fixture(autouse=True)
def deny_native(monkeypatch):
    guard = DenyNative()
    monkeypatch.setattr(sys, "meta_path", [guard, *sys.meta_path])
    yield guard
    assert guard.attempts == []
    assert not [n for n in sys.modules if any(p.startswith(("pyoomph", "_pyoomph", "gmsh"))
                                             for p in n.split("."))]


def dump_header(reference, marker="init"):
    """Binary parser fixture only, with no native solution or fields."""
    def integer(n):
        return n.to_bytes(8, "little", signed=True)

    def string(s):
        return integer(len(s)) + s.encode("ascii")

    return (string("pyoomph_dump") + string("0.1.6") + string("global")
        + struct.pack("<d", 8.0) + integer(9) + integer(0) + integer(6)
        + integer(1) + string(reference) + integer(1) + integer(2)
        + b"SOFTWARE FIXTURE: NEVER NATIVE LOAD" + integer(1) + string(marker)
        + integer(0) + integer(0) + string("EOF_pyoomph"))


def restart(f):
    return REAL_RESTART(f.packet_path, f.case, f.case_record["sha256"],
        component=f.component, environment=f.environment, azimuthal_stability=False)


def strict_record(directory, parent, result):
    """Fabricate ONLY test data, outside every tracked/source context."""
    directory.mkdir(parents=True, exist_ok=True)
    subject = {key: parent[key] for key in ("case", "packet", "summary", "qualification")}
    out = Path(parent["qualification"]["path"]).parent
    exit_record = {"schema": action.SCHEMA + "/direct-exit", "subject": subject,
                   "exit_code": 0, "direct": True, "completed": True}
    native_exit = write(directory / "native-exit.json", {**exit_record, "role": "native"})
    cli_exit = write(directory / "cli-exit.json", {**exit_record, "role": "cli"})
    success = write(directory / "cli-success.json", result)
    custody = {"storage_id": "software:archive", "relative_path": "synthetic-only",
               "kind": "raw_outputs", "state": "verified", "custody": "primary_archive"}
    archive_file = directory / "archive.fixture"
    archive_file.write_bytes(b"SOFTWARE TEST archive placeholder, no native data")
    restart = result["producer_restart"]
    artifacts = [*subject.values(), native_exit, cli_exit, success, restart["parent_manifest"],
                 restart["state"], *restart["meshes"]]
    artifacts.extend(result[key] for key in ("qualification_policy", "admission", "reservation",
        "spent_claim", "execution_policy", "execution_admission", "permanent_claim", "whole_path_claim")
        if key in result)
    artifacts = list({item["path"]: {key: item[key] for key in ("path", "sha256")}
                      for item in artifacts}.values())
    archive = write(directory / "archive-manifest.json", {"schema": action.SCHEMA + "/archive",
        "subject": subject, "complete": True, "archive": record(archive_file),
        "artifacts": [{"file": item, "bytes": Path(item["path"]).stat().st_size} for item in artifacts],
        "custody": custody})
    simulation = {"id": "software-run", "reservation_id": "software/run",
                  "run_path": str(out.parent), "status": "post_processed",
                  "data_locations": [{**custody, "protocol_files_verified_at": "2026-01-01T00:00:00Z"}]}
    simulation_hash = action.hashlib.sha256(json.dumps(simulation, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    reservation = {"id": "software/run", "state": "released", "closeout_evidence": {
        "reservation_id": "software/run", "simulation_id": "software-run",
        "simulation_status": "post_processed", "generation_sha256": "e" * 64,
        "live": {"status": "idle"}, "custody": custody}}
    identity = action.shared.directory_identity(out)
    cli_stdout = directory / "strict-release.stdout"
    cli_stdout.write_text("RELEASED software/run\nSOURCE_COMMIT " + "a" * 40 + "\n")
    checksum = directory / "archive.sha256"
    checksum.write_text(action.shared.digest(archive_file) + "  archive.fixture\n")
    evidence = {"cli_stdout": record(cli_stdout),
        "released_history": write(directory / "released-history.json", {"reservation": reservation}),
        "archive_checksum": record(checksum)}
    value = {"schema": action.SCHEMA + "/root-strict-consumption", "subject": subject,
        "native_exit": native_exit, "cli_exit": cli_exit, "success_receipt": success,
        "output": {"path": str(out), "precreated_empty": True, "exclusive_owned_writer": True,
                   "identity_before": identity, "identity_after": identity},
        "archive_manifest": archive,
        "state_simulation": write(directory / "state-simulation.json", simulation),
        "state_reservation": write(directory / "state-reservation.json", reservation),
        "state_release": write(directory / "state-release.json", {
            "decision": "release", "stage": "verified", "simulation_sha256": simulation_hash,
            "reservation_generation": "e" * 64, "source_evidence": evidence})}
    return write(directory / "strict-consumption.json", value)


def sync_parent(f, *, sync_result=True):
    f.root_parent["summary"] = write(f.summary_path, f.summary)
    f.packet["parent_manifest"] = write(f.manifest_path, f.manifest)
    f.root_parent["packet"] = write(f.packet_path, f.packet)
    if sync_result:
        f.root_parent["qualification"] = write(f.qualification_path, f.qualification)
    f.root_parent["strict_consumption"] = strict_record(f.meta / "strict", f.root_parent,
                                                        f.qualification)
    f.parent_record = write(f.meta / "parent.json", f.root_parent)
    return f


def make_policy(f, index=0, parent_record=None):
    directory = f.work / "child-runs" / "attempts" / f"step-{index}"
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("base", "segments", "runtime"):
        (directory / name).mkdir(exist_ok=True)
    case_record = f.path["cases"][index]
    case = action.read_bound(case_record)
    launch = write(f.meta / f"launch-{index}.json", {
        "schema": "pyoomph-run-manifest-v1", "case": case_record, "case_id": case["case_id"],
        "fem_commit": f.component["head"], "pyoomph_commit": action.model.PYOOMPH_COMMIT,
        "core_sha256": f.environment["native_core"]["sha256"],
        "runner": {"path": str(action.ROOT / action.DRIVER), "sha256": "c" * 64},
        "environment_receipt": f.env_record})
    attempt = write(directory / "attempt.json", {"schema": "pyoomph-attempt-v1",
        "attempt_id": directory.name, "created_at": "2026-01-01T00:00:00Z", "manifest": launch})
    policy = {"schema": action.SCHEMA, "action_id": f.path["action_ids"][index],
        "path": f.path_record, "index": index, "parent": parent_record or f.parent_record,
        "case": case_record, "attempt": attempt, "output": str(directory / "runtime"),
        "output_identity": {"mode": "precreated_empty",
            "parent": action.shared.directory_identity(directory),
            "directory": action.shared.directory_identity(directory / "runtime", timestamps=True)},
        "budget": f.grant_record, "not_after_utc": f.path["not_after_utc"],
        **{key: f.path[key] for key in action.SOURCE_KEYS}}
    return policy, write(f.meta / f"policy-{index}.json", policy)


@pytest.fixture
def contract(tmp_path, monkeypatch):
    f = final_fixture.__wrapped__(tmp_path, monkeypatch)
    f.work, f.meta = tmp_path, tmp_path / "authority"
    f.meta.mkdir()
    f.case_record = f.policy["case"]
    f.summary["frame_speed"] = 0.1
    f.manifest.update(schema="pyoomph-runner-manifest-v1", case_sha256=f.case_record["sha256"],
        case_id=f.case["case_id"], case_fields_used=list(action.model.CASE_FIELDS_USED),
        component=f.component, component_commit=f.component["head"], pyoomph=f.environment,
        azimuthal_stability=False)
    state = Path(f.packet["state"]["path"])
    mesh = state.with_name("mesh.msh")
    mesh.write_bytes(b"SOFTWARE mesh fixture, never native loaded")
    state.write_bytes(dump_header("mesh.msh"))
    f.packet.update(schema=action.runner.RESUME_SCHEMA, case_sha256=f.case_record["sha256"],
        mesh_reference_base=str(state.parent), state={**record(state), "format": "portable_file"},
        meshes=[{**record(mesh), "stored_path": mesh.name}], mesh_exchange={mesh.name: str(mesh)})
    f.packet["parent_manifest"] = write(f.manifest_path, f.manifest)
    f.packet_record = write(f.packet_path, f.packet)
    f.summary_record = write(f.summary_path, f.summary)
    # Keep the binary/source authority layer explicitly doubled. The UNCHANGED
    # actual restart validator and final predicate run in all new tests.
    monkeypatch.setattr(action.runner, "_parent_source_contract", lambda *a, **k: {"software_double": True})
    monkeypatch.setattr(action.runner, "validate_restart", REAL_RESTART)
    monkeypatch.setattr(action.runner, "verify_restart_artifacts", REAL_ARTIFACTS)
    monkeypatch.setattr(action, "verify_source", lambda c: "c" * 64)
    monkeypatch.setattr(action, "qualifier_source", lambda *args: None)
    qualified = restart(f)
    f.policy.update(packet=f.packet_record, summary=f.summary_record)
    qout = Path(f.policy["output"])
    qout.mkdir()
    f.policy["output_identity"] = {"mode": "precreated_empty",
        "parent": action.shared.directory_identity(qout.parent),
        "directory": action.shared.directory_identity(qout, timestamps=True)}
    qpolicy_record = write(f.meta / "qualification-policy.json", f.policy)
    caps = dict.fromkeys(action.final.CAPS, 50)
    reservation = write(f.meta / "qualification-reservation.json", {
        "policy": qpolicy_record, "whole_allowance_reserved": True, "caps": caps,
        "prior_expenditure": {"software_fixture": True}, "historical_totals": {"actual_updates": None}})
    admission = write(f.meta / "qualification-admission.json", {"policy": qpolicy_record,
                                                              "reservation": reservation})
    spent = write(f.meta / "qualification-spent.json", {"policy": qpolicy_record,
        "admission": admission, "reservation": reservation, "whole_allowance_spent": True,
        "refunds": False})
    measured = {name: f.summary[name] for name in action.METRICS}
    measured.update(Lhat=2.0, physical_gas_mean_pressure=3.0)
    signature = qualified["roundtrip"]["after"]
    f.qualification = {"schema": action.final.SCHEMA + "/result", "native_qualified": True,
        "qualification_policy": qpolicy_record, "admission": admission,
        "producer_summary": f.summary_record, "producer_restart": qualified,
        "parent_inventory": action.final.tree_inventory(f.parent.parent),
        "before": copy.deepcopy(signature), "after": copy.deepcopy(signature),
        "measurements": [copy.deepcopy(measured), copy.deepcopy(measured)],
        "lifecycle_debits": dict(action.final.LIFECYCLE_MINIMA),
        "producer_scalar_agreement": dict.fromkeys(action.METRICS, True), "spent_claim": spent,
        "reservation": reservation, "prior_expenditure": {"software_fixture": True},
        "historical_totals": {"actual_updates": None}, "claim": "SOFTWARE DOUBLE ONLY",
        "original_process_equivalence": "UNESTABLISHED", "paper_equivalence": "UNKNOWN"}
    f.qualification_path = qout / "final-qualification.json"
    f.root_parent = {"schema": action.SCHEMA + "/parent", "kind": "ordinary_final",
        "case": f.case_record, "packet": f.packet_record, "summary": f.summary_record,
        "qualification": {}, "strict_consumption": {}}
    sync_parent(f)
    original_launch = action.read_bound(action.read_bound(f.policy["attempt"])["manifest"])
    f.env_record = original_launch["environment_receipt"]
    children = []
    # These values are synthetic test inputs, not a selected scientific ladder.
    for index, value in enumerate((0.019, 0.018)):
        child = copy.deepcopy(f.case)
        child["case_id"] = f"software-ca-{index}"
        child["physics"]["ca_in"] = value
        children.append(write(f.meta / f"child-case-{index}.json", child))
    f.path = {"schema": action.SCHEMA + "/path", "path_id": "software-path",
        "root": f.parent_record, "direction": "decreasing", "values": [0.019, 0.018],
        "cases": children, "action_ids": ["software-step-0", "software-step-1"],
        "source_caps": dict(action.SOURCE_CAPS), "not_after_utc": "2099-01-01T00:00:00Z",
        "source_commit": f.component["head"], "driver_sha256": "c" * 64,
        "pyoomph_commit": action.model.PYOOMPH_COMMIT, "native_core_sha256": "b" * 64}
    f.path_record = write(f.meta / "ca-path.json", f.path)
    f.grant["remaining_new_allowances"].update(native_solve_entries=2,
        newton_allowance=min(40, f.case["solve"]["max_newton_iterations"]))
    f.grant.update(schema=action.SCHEMA + "/budget", action_id=f.path["path_id"],
        scope={"path": f.path_record, **{key: f.path[key] for key in action.SOURCE_KEYS}},
        remaining_new_allowances=[copy.deepcopy(f.grant["remaining_new_allowances"]) for _ in children])
    f.grant_record = write(f.meta / "ca-grant.json", f.grant)
    f.step_policy, f.step_record = make_policy(f)
    return f


def checked(f):
    return action.prepare_step(f.step_record, component=f.component, environment=f.environment)


@pytest.mark.parametrize("operation", ["snapshot", "save_state", "load_state", "restore", "get_residuals", "newton_allowance"])
def test_review_known_insufficient_success_path_is_refused(contract, operation):
    f = contract
    caps = f.grant["remaining_new_allowances"][0]
    caps[operation] = action.lifecycle_minima(action.read_bound(f.path["cases"][0]))[operation] - 1
    f.step_policy["budget"] = write(f.meta / "ca-grant.json", f.grant)
    f.step_record = write(f.meta / "policy-0.json", f.step_policy)
    before = action.final.tree_inventory(f.work)
    with pytest.raises(ValueError, match="necessary wrapper"):
        checked(f)
    assert action.final.tree_inventory(f.work) == before


def test_review_malformed_nested_object_is_cli_refusal(contract, monkeypatch, capsys):
    f = contract
    def malformed(*args, **kwargs):
        return "not an object".get("live")
    monkeypatch.setattr(action, "prepare_step", malformed)
    assert action.main([f.step_policy["case"]["path"], "--out", f.step_policy["output"],
        "--policy", f.step_record["path"], "--policy-sha256", f.step_record["sha256"], "--check"]) == 2
    assert "Refusal:" in capsys.readouterr().err


@pytest.mark.parametrize("tree", ["source", "producer", "qualifier"])
def test_review_ledger_cannot_overlap_immutable_custody(contract, monkeypatch, tree):
    f = contract
    d = checked(f)
    destination = {"source": action.ROOT,
        "producer": Path(d["parent"]["restart"]["parent_manifest"]["path"]).parent.parent,
        "qualifier": Path(d["parent"]["parent"]["qualification"]["path"]).parent.parent}[tree]
    authority = {**d["ledger_authority"], "ledger_root": str(destination / "forbidden-ledger")}
    monkeypatch.setattr(action, "grant_for", lambda *args: (d["grant"], authority))
    before = action.final.tree_inventory(f.work)
    with pytest.raises(ValueError, match="immutable ancestor custody"):
        checked(f)
    assert action.final.tree_inventory(f.work) == before


@pytest.mark.parametrize("role", ["cli_stdout", "released_history", "archive_checksum"])
def test_lifecycle_normalized_release_binds_direct_evidence(contract, role):
    f = contract
    strict = action.read_bound(f.root_parent["strict_consumption"])
    release = action.read_bound(strict["state_release"])
    path = Path(release["source_evidence"][role]["path"])
    path.write_text("{}" if role == "released_history" else "wrong direct evidence\n")
    release["source_evidence"][role] = record(path)
    strict["state_release"] = write(Path(strict["state_release"]["path"]), release)
    f.root_parent["strict_consumption"] = write(Path(f.root_parent["strict_consumption"]["path"]), strict)
    f.parent_record = write(f.meta / "parent.json", f.root_parent)
    with pytest.raises(ValueError, match="direct CLI/history/checksum"):
        parent_checked(f)


def parent_checked(f):
    return action.admit_parent(f.parent_record, component=f.component, environment=f.environment)


def test_final_parent_and_check_are_read_only(contract, capsys):
    f = contract
    before = action.final.tree_inventory(f.work)
    assert parent_checked(f)["index"] == -1
    assert checked(f)["metadata_checked"] is True
    assert action.main([f.step_policy["case"]["path"], "--out", f.step_policy["output"],
        "--policy", f.step_record["path"], "--policy-sha256", f.step_record["sha256"], "--check"]) == 0
    assert json.loads(capsys.readouterr().out)["native_authorised"] is False
    assert action.final.tree_inventory(f.work) == before


@pytest.mark.parametrize("fault", ["bo1p2", "relabel", "final_dump", "az", "failure_file",
    "qualification_failure", "packet_mismatch", "scalar", "missing_strict", "incomplete_result",
    "measurement_difference", "history_difference", "truthy_flag", "extra_metric"])
def test_parent_refusals(contract, fault):
    f = contract
    if fault == "bo1p2":
        # The actual intermediate shape: target 1.56/index 16, attained 1.2/index 12.
        f.packet["stage"].update(bond_index=12, bond=action.model.stationary_bond_schedule(f.case)[12])
        f.summary.update(status="phase_completed", scientific_status="phase_checks_passed", completion_reached=False)
        f.summary["stationary_phase"].update(stop_after_bond_index=12, attained_bond=1.2, case_target_reached=False)
    elif fault == "relabel":
        f.summary["stationary_phase"]["stop_after_bond_index"] = 12
    elif fault == "final_dump":
        f.summary["stationary_phase"]["verified_checkpoint"]["resume_packet"] = "final.dump"
    elif fault == "az":
        f.packet["azimuthal_stability"] = True
    elif fault == "failure_file":
        (f.parent / "ca-step-failure.json").write_text("{}")
    elif fault == "qualification_failure":
        f.qualification_path.with_name("qualification-failure.json").write_text("{}")
    elif fault == "packet_mismatch":
        f.qualification["producer_restart"]["packet"]["sha256"] = "0" * 64
    elif fault == "scalar":
        for values in f.qualification["measurements"]:
            values["upper_flux"] += 1e-12  # Still passes flux gate; exact agreement must fail.
    elif fault == "missing_strict":
        f.root_parent["strict_consumption"] = None
        f.parent_record = write(f.meta / "parent.json", f.root_parent)
        with pytest.raises(ValueError):
            parent_checked(f)
        return
    elif fault == "incomplete_result":
        del f.qualification["spent_claim"]
    elif fault == "measurement_difference":
        f.qualification["measurements"][1]["Lhat"] += 1
    elif fault == "history_difference":
        f.qualification["after"]["serialized_state"]["payload_sha256"] = "0" * 64
    elif fault == "truthy_flag":
        f.qualification["native_qualified"] = 1
    else:
        f.qualification["producer_scalar_agreement"]["extra"] = True
    sync_parent(f)
    with pytest.raises(ValueError):
        parent_checked(f)


@pytest.mark.parametrize("fault", ["native_exit", "cli_exit", "custody", "identity", "receipt",
    "archive", "release", "reservation", "simulation"])
def test_strict_root_evidence_is_required(contract, fault):
    f = contract
    strict = action.read_bound(f.root_parent["strict_consumption"])
    if fault in {"native_exit", "cli_exit"}:
        obj = action.read_bound(strict[fault]); obj["exit_code"] = False
        strict[fault] = write(Path(strict[fault]["path"]), obj)
    elif fault == "custody":
        strict["output"]["exclusive_owned_writer"] = False
    elif fault == "identity":
        strict["output"]["identity_after"]["inode"] += 1
    elif fault == "receipt":
        strict["success_receipt"] = write(f.meta / "incomplete-success.json", {"native_qualified": True})
    else:
        field = {"archive": "archive_manifest", "release": "state_release",
                 "reservation": "state_reservation", "simulation": "state_simulation"}[fault]
        obj = action.read_bound(strict[field])
        if fault == "archive":
            obj["artifacts"] = []
        elif fault == "release":
            obj["stage"] = "pending"
        elif fault == "reservation":
            obj["state"] = "active"
        else:
            obj["status"] = "failed"
        strict[field] = write(Path(strict[field]["path"]), obj)
    f.root_parent["strict_consumption"] = write(f.meta / "strict" / "strict-consumption.json", strict)
    f.parent_record = write(f.meta / "parent.json", f.root_parent)
    with pytest.raises(ValueError):
        parent_checked(f)


@pytest.mark.parametrize("field", ["bond", "vhat", "domain_over_r", "template", "tolerance", "units", "extra"])
def test_whole_case_equality(contract, field):
    f = contract
    child = action.read_bound(f.path["cases"][0])
    if field in {"bond", "vhat", "domain_over_r"}:
        child["physics"][field] += 0.1
    elif field == "template":
        child["mesh"]["template"] = action.corner.ORIGINAL_TEMPLATE
    elif field == "tolerance":
        child["tolerances"]["newton"] *= 10
    elif field == "units":
        child["nondimensionalization"]["liquid_viscosity"] = 2
    else:
        child["unconsumed_extra"] = True
    with pytest.raises(ValueError):
        action.validate_child_case(f.case, child)


@pytest.mark.parametrize("fault", ["nonmonotone", "nine", "caps", "deadline", "hash", "root", "bool_index"])
def test_ladder_refusals(contract, fault):
    f = contract
    if fault == "hash":
        f.step_policy["path"]["sha256"] = "0" * 64
    elif fault == "bool_index":
        f.step_policy["index"] = True
    else:
        if fault == "nonmonotone":
            f.path["values"][1] = 0.021
        elif fault == "nine":
            f.path["values"] *= 5
        elif fault == "caps":
            f.path["source_caps"]["callbacks_total"] += 1
        elif fault == "deadline":
            f.path["not_after_utc"] = "2000-01-01T00:00:00Z"
        else:
            f.path["root"] = f.step_record
        f.step_policy["path"] = write(f.meta / "ca-path.json", f.path)
    f.step_record = write(f.meta / "policy-0.json", f.step_policy)
    with pytest.raises(ValueError):
        checked(f)


def test_parent_applies_clean_source_and_pin_itself(contract):
    f = contract
    f.component["clean"] = False
    with pytest.raises(ValueError, match="clean"):
        parent_checked(f)
    f.component["clean"] = True
    f.environment["commit"] = "0" * 40
    with pytest.raises(ValueError, match="exact commit"):
        parent_checked(f)


def test_real_driver_guards_inspect_committed_bytes(contract, monkeypatch):
    f = contract
    raw = (action.ROOT / action.DRIVER).read_bytes()
    monkeypatch.setattr(action.runner, "_git", lambda *args: raw)
    assert REAL_SOURCE(f.component) == action.hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(action.runner, "_git", lambda *args: b"wrong committed bytes")
    with pytest.raises(ValueError, match="committed with these exact bytes"):
        REAL_SOURCE(f.component)
    qpolicy = action.read_bound(f.qualification["qualification_policy"])
    qraw = (action.ROOT / action.final.DRIVER).read_bytes()
    qpolicy["driver_sha256"] = action.hashlib.sha256(qraw).hexdigest()
    monkeypatch.setattr(action.runner, "_git", lambda *args: qraw)
    REAL_QUALIFIER_SOURCE(qpolicy, f.component, f.environment)
    monkeypatch.setattr(action.runner, "_git", lambda *args: None)
    with pytest.raises(ValueError, match="qualification source"):
        REAL_QUALIFIER_SOURCE(qpolicy, f.component, f.environment)


def test_relabelled_bo1p2_case_is_not_a_contract_root(contract):
    f = contract
    case = copy.deepcopy(f.case)
    case["physics"]["bond"] = 1.2
    f.root_parent["case"] = write(f.meta / "relabelled-case.json", case)
    f.parent_record = write(f.meta / "parent.json", f.root_parent)
    with pytest.raises(ValueError, match="Bo1.56"):
        parent_checked(f)
