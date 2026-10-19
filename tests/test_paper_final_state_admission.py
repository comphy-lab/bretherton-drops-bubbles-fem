"""Synthetic metadata contracts; no native state is constructed or loaded."""

from __future__ import annotations

import copy
import importlib.abc
import sys
from pathlib import Path

import pytest
from test_paper_same_bond_admission import contract as intermediate_fixture
from test_paper_same_bond_admission import record, write

from runners import paper_final_state_qualification as action

REAL_VERIFY_SOURCE = action.verify_source


class DenyNative(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if any(part.startswith(("pyoomph", "_pyoomph", "gmsh")) for part in fullname.split(".")):
            self.attempts.append(fullname)
            raise ImportError("native imports denied: " + fullname)


@pytest.fixture(autouse=True)
def deny_native(monkeypatch):
    guard = DenyNative()
    monkeypatch.setattr(sys, "meta_path", [guard, *sys.meta_path])
    yield guard
    assert guard.attempts == []
    assert not [name for name in sys.modules if name.startswith(("pyoomph", "_pyoomph", "gmsh"))]


def sync(f):
    f.policy["summary"] = write(f.summary_path, f.summary)
    f.packet["parent_manifest"] = write(f.manifest_path, f.manifest)
    f.policy["packet"] = write(f.packet_path, f.packet)
    f.policy_record = write(f.policy_path, f.policy)
    return f


@pytest.fixture
def contract(tmp_path, monkeypatch):
    # The inherited fixture explicitly doubles the generic binary/source layer.
    # These tests exercise the new final predicate and real hash/custody layer.
    f = intermediate_fixture.__wrapped__(tmp_path, monkeypatch)
    last = len(action.model.stationary_bond_schedule(f.case)) - 1
    target = f.case["physics"]["bond"]
    directory = f.parent / "checkpoints" / f"bond_{last:03d}"
    directory.mkdir()
    state, mesh = directory / "state.dump", directory / "mesh.fixture"
    state.write_text("synthetic final state, never loaded")
    mesh.write_text("synthetic mesh, never loaded")
    f.packet_path = directory / "resume.json"
    f.packet.update(azimuthal_stability=False,
                    state={**record(state), "format": "portable_file"},
                    meshes=[{**record(mesh), "stored_path": mesh.name}],
                    mesh_exchange={mesh.name: str(mesh)})
    f.packet["stage"].update(bond_index=last, bond=target)
    signature = {"arrays": {name: {"sha256": "d" * 64, "shape": [3], "dtype": "float64"}
                    for name in ("free_dofs", "positional_dof_mask", "pinned_values_with_positions",
                                 "interface_z", "interface_r")},
                 "serialized_state": {"payload_sha256": "e" * 64, "sha256": "f" * 64,
                                      "bc_cache_marker": "init"},
                 "parameters": {"Ca_in": f.case["physics"]["ca_in"], "Bo": target},
                 "bc_cache_marker": "init", "layout": {"ndof": 3, "mode_setup": False,
                    "base_mode": None, "dof_layout_sha256": "a" * 64,
                    "dof_names": ["globals/U", "gas_volume/pressure"]},
                 "time": 0.0, "volume": f.summary["gas_volume"], "frame_speed": 0.1}
    f.packet["roundtrip"] = {"verified": True, "layout": signature["layout"],
                             "stationary_residual_linf": 0.0,
                             "before": copy.deepcopy(signature), "after": copy.deepcopy(signature),
                             "bc_preparation": {"verified": True, "before": copy.deepcopy(signature),
                                                "after": copy.deepcopy(signature)},
                             "snapshot_restore": {"verified": True, "before": copy.deepcopy(signature),
                                                  "after": copy.deepcopy(signature)}}
    f.summary.update(status="completed", scientific_status="checks_passed",
                     completion_reached=True, bond=target)
    f.summary["stationary_phase"].update(stop_after_bond_index=last, attained_bond=target,
                                        case_target_reached=True,
                                        verified_checkpoint={"bond_index": last, "bond": target,
                                            "resume_packet": str(f.packet_path.relative_to(f.parent))})
    f.policy = {key: value for key, value in f.policy.items() if key in action.POLICY_KEYS}
    f.policy["schema"] = action.SCHEMA
    attempt = action.shared.read_object(Path(f.policy["attempt"]["path"]))
    launch_path = Path(attempt["manifest"]["path"])
    launch = action.shared.read_object(launch_path)
    launch["runner"]["path"] = str(action.ROOT / action.DRIVER)
    attempt["manifest"] = write(launch_path, launch)
    f.policy["attempt"] = write(Path(f.policy["attempt"]["path"]), attempt)
    monkeypatch.setattr(action, "verify_source", lambda component: "c" * 64)
    return sync(f)


def checked(f):
    return action.admit(f.policy_record, component=f.component, environment=f.environment)


def test_final_endpoint_is_separate_from_intermediate(contract):
    f = contract
    before = action.tree_inventory(f.policy["parent_attempt_root"])
    d = checked(f)
    assert d["metadata_checked"] is True and d["native_qualified"] is False
    assert all(d["producer_measures"]["checks"].values())
    assert action.tree_inventory(f.policy["parent_attempt_root"]) == before
    with pytest.raises(ValueError, match="intermediate"):
        action.corner.validate_qualified_summary(f.summary, f.case, d["restart"])
    assert not Path(f.policy["output"]).exists()


@pytest.mark.parametrize("fault", ["partial", "pressure_failed", "phase_flag", "target_flag",
    "bool_index", "foreign_bond", "unchecked_final", "extra_check", "truthy_check", "nonfinite",
    "raw_pressure", "raw_volume", "cached_flux", "pending", "unverified", "history", "bc",
    "lineage", "inactive", "az", "empty_signature", "preparation_history", "missing_pins"])
def test_refuses_unqualified_final(contract, fault):
    f = contract
    if fault == "partial":
        f.summary.update(status="phase_completed", completion_reached=False)
    elif fault == "pressure_failed":
        f.summary["scientific_status"] = "checks_failed"
    elif fault == "phase_flag":
        del f.summary["phase_completion_reached"]
    elif fault == "target_flag":
        f.summary["stationary_phase"]["case_target_reached"] = False
    elif fault == "bool_index":
        f.packet["stage"]["bond_index"] = True
    elif fault == "foreign_bond":
        f.summary["bond"] += 1
    elif fault == "unchecked_final":
        f.summary["stationary_phase"]["verified_checkpoint"]["resume_packet"] = "checkpoints/final.dump"
    elif fault == "extra_check":
        f.summary["checks"]["extra"] = True
    elif fault == "truthy_check":
        f.summary["checks"]["stationary"] = 1
    elif fault == "nonfinite":
        f.summary_path.write_text('{"value": 1e999}')
        f.policy["summary"] = record(f.summary_path)
        f.policy_record = write(f.policy_path, f.policy)
        with pytest.raises(ValueError, match="finite"):
            checked(f)
        return
    elif fault == "raw_pressure":
        f.summary["lower_pressure_rms"] = 1.0
    elif fault == "raw_volume":
        f.summary["surface_volume"] *= 2
    elif fault == "cached_flux":
        f.summary["flux_absolute_error"] = 1.0
    elif fault == "pending":
        f.packet["stage"]["kind"] = "pending_polish"
    elif fault == "unverified":
        f.packet["roundtrip"]["verified"] = False
    elif fault == "history":
        f.packet["roundtrip"]["before"]["serialized_state"]["payload_sha256"] = "f" * 64
    elif fault == "bc":
        f.packet["roundtrip"]["after"]["bc_cache_marker"] = "stationary"
    elif fault == "lineage":
        f.summary["corner_lineage"] = {}
    elif fault == "inactive":
        f.summary["corner_refinement_active"] = False
    elif fault == "az":
        f.packet["azimuthal_stability"] = True
    elif fault == "empty_signature":
        f.packet["roundtrip"]["before"] = {}
    elif fault == "preparation_history":
        f.packet["roundtrip"]["bc_preparation"]["after"]["time"] += 1
    elif fault == "missing_pins":
        del f.packet["roundtrip"]["before"]["arrays"]["pinned_values_with_positions"]
    sync(f)
    with pytest.raises(ValueError):
        checked(f)


def test_canonical_hash_and_entire_attempt_binding(contract):
    f = contract
    d = checked(f)
    Path(f.policy["summary"]["path"]).write_text("stale")
    with pytest.raises(ValueError, match="bound input bytes changed"):
        checked(f)
    sync(f)
    (f.parent.parent / "unrelated-history.txt").write_text("synthetic retained history")
    assert checked(f)["parent_inventory"] != d["parent_inventory"]


@pytest.mark.parametrize("mode", ["precreated_empty", "occupied", "parent", "wrong_runner"])
def test_output_and_real_runner_contract(contract, mode):
    f = contract
    out = Path(f.policy["output"])
    if mode in {"precreated_empty", "occupied"}:
        out.mkdir()
        if mode == "occupied":
            (out / "old").write_text("occupied")
        f.policy["output_identity"].update(mode="precreated_empty",
            directory=action.shared.directory_identity(out, timestamps=True))
    elif mode == "parent":
        f.policy["output"] = str(f.parent)
    else:
        attempt = read_attempt = action.shared.read_object(Path(f.policy["attempt"]["path"]))
        launch_path = Path(read_attempt["manifest"]["path"])
        launch = action.shared.read_object(launch_path)
        launch["runner"]["path"] = "wrong-runner"
        attempt["manifest"] = write(launch_path, launch)
        f.policy["attempt"] = write(Path(f.policy["attempt"]["path"]), attempt)
    sync(f)
    if mode == "precreated_empty":
        assert checked(f)["native_qualified"] is False
    else:
        with pytest.raises(ValueError):
            checked(f)


@pytest.mark.parametrize("raw", ['{"x":1,"x":2}', '{"x":NaN}', '{"x":1e999}', '[]'])
def test_strict_json(contract, raw):
    contract.policy_path.write_text(raw)
    with pytest.raises(ValueError):
        action.admit(record(contract.policy_path))


def test_cli_requires_real_case_and_out(contract, capsys):
    f = contract
    argv = [f.policy["case"]["path"], "--out", f.policy["output"], "--policy", str(f.policy_path),
            "--policy-sha256", f.policy_record["sha256"]]
    assert action.main([*argv, "--check"]) == 0
    assert '"native_qualified": false' in capsys.readouterr().out
    assert action.main(argv) == 2
    assert "root admission" in capsys.readouterr().err
    argv[0] = str(f.summary_path)
    assert action.main([*argv, "--check"]) == 2
    assert "real policy inputs" in capsys.readouterr().err


@pytest.mark.parametrize("fault,reason", [("parameters", "forcing or literal BC"),
    ("residual", "residual fails"), ("state_path", "own portable state"),
    ("mesh_path", "own portable state")])
def test_targeted_final_bindings(contract, fault, reason):
    f = contract
    restart = copy.deepcopy(checked(f)["restart"])
    if fault == "parameters":
        for sig in (restart["roundtrip"]["before"], restart["roundtrip"]["after"],
                    restart["roundtrip"]["snapshot_restore"]["before"],
                    restart["roundtrip"]["snapshot_restore"]["after"]):
            sig["parameters"]["Bo"] += 1
    elif fault == "residual":
        restart["roundtrip"]["stationary_residual_linf"] = 1.0
    elif fault == "state_path":
        restart["state"]["path"] = str(f.parent / "wrong.dump")
    else:
        restart["meshes"][0]["path"] = str(f.parent / "wrong.msh")
    with pytest.raises(ValueError, match=reason):
        action.validate_final_summary(f.summary, f.case, restart)


def test_real_source_guard(contract, monkeypatch):
    raw = (action.ROOT / action.DRIVER).read_bytes()
    monkeypatch.setattr(action.runner, "_git", lambda *args: raw)
    assert REAL_VERIFY_SOURCE(contract.component) == action.hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(action.runner, "_git", lambda *args: b"wrong source")
    with pytest.raises(ValueError, match="committed with these exact bytes"):
        REAL_VERIFY_SOURCE(contract.component)


def test_walk_error_is_not_silent(contract, monkeypatch):
    def walk(root, *, followlinks, onerror):
        onerror(PermissionError("synthetic denied directory"))
        return iter(())
    monkeypatch.setattr(action.os, "walk", walk)
    with pytest.raises(ValueError, match="inventory failed"):
        action.tree_inventory(contract.policy["parent_attempt_root"])


def test_check_rejects_admission_before_metadata(contract, capsys):
    assert action.main([contract.policy["case"]["path"], "--out", contract.policy["output"],
        "--policy", str(contract.policy_path), "--policy-sha256", contract.policy_record["sha256"],
        "--check", "--admission", "unused"]) == 2
    assert "cannot be combined" in capsys.readouterr().err


@pytest.mark.parametrize("fault,reason", [("meshes", "nonempty list"),
    ("created_at", "timestamp is malformed"), ("pyoomph", "records must be objects"),
    ("environment_receipt", "file record requires")])
def test_malformed_metadata_is_clean_refusal(contract, fault, reason):
    f = contract
    if fault == "meshes":
        f.packet["meshes"] = None
    else:
        attempt_path = Path(f.policy["attempt"]["path"])
        attempt = action.read_bound(f.policy["attempt"])
        if fault == "created_at":
            attempt["created_at"] = None
        else:
            launch_path = Path(attempt["manifest"]["path"])
            launch = action.read_bound(attempt["manifest"])
            if fault == "pyoomph":
                receipt_path = Path(launch["environment_receipt"]["path"])
                receipt = action.read_bound(launch["environment_receipt"])
                receipt["pyoomph"] = []
                launch["environment_receipt"] = write(receipt_path, receipt)
            else:
                del launch["environment_receipt"]
            attempt["manifest"] = write(launch_path, launch)
        f.policy["attempt"] = write(attempt_path, attempt)
    sync(f)
    with pytest.raises(ValueError, match=reason):
        checked(f)
