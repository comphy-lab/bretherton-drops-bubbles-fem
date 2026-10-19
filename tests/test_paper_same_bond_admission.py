"""Metadata/software contracts using synthetic parent records; no native evidence."""

from __future__ import annotations

import importlib.abc
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


class DenyNative(importlib.abc.MetaPathFinder):
    def __init__(self):
        self.attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if any(part.startswith(("pyoomph", "_pyoomph")) for part in fullname.split(".")):
            self.attempts.append(fullname)
            raise ImportError("native imports denied: " + fullname)


from runners import paper_same_bond_remesh as action

REAL_VERIFY_SOURCE = action.verify_source


@pytest.fixture(autouse=True)
def deny_native(monkeypatch):
    finder = DenyNative()
    monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
    yield finder
    assert not finder.attempts


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")
    return {"path": str(path), "sha256": action.digest(path)}


def record(path):
    return {"path": str(path), "sha256": action.digest(path)}


def sync(f):
    f.summary_record = write(f.summary_path, f.summary)
    f.manifest_record = write(f.manifest_path, f.manifest)
    f.packet["parent_manifest"] = f.manifest_record
    f.packet_record = write(f.packet_path, f.packet)
    f.policy.update(packet=f.packet_record, summary=f.summary_record)
    f.grant["scope"] = {
        key: f.policy[key]
        for key in (
            "source_commit",
            "driver_sha256",
            "pyoomph_commit",
            "native_core_sha256",
            "case",
            "packet",
            "summary",
            "parent_attempt_root",
            "output",
            "transfer",
            "polish",
        )
    }
    f.policy["budget"] = write(f.grant_path, f.grant)
    f.policy_record = write(f.policy_path, f.policy)
    return f


@pytest.fixture
def contract(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    case = json.loads(
        (root / "validation/herradaEtAl_paper_model/cases/h15-bo1p56-corner-q4.json").read_text()
    )
    case_record = write(tmp_path / "case.json", case)
    parent = tmp_path / "prior-attempt" / "runtime"
    parent.mkdir(parents=True)
    state = parent / "checkpoints/bond_010/state.fixture"
    state.parent.mkdir(parents=True)
    state.write_text("synthetic software state; never native-loaded")
    mesh = state.with_name("mesh.fixture")
    mesh.write_text("synthetic software mesh; never native-loaded")
    volume = action.model.case_geometry(case).volume
    bond = action.model.stationary_bond_schedule(case)[10]
    lineage = {
        "schema": action.corner.LINEAGE_SCHEMA,
        "target_case_sha256": case_record["sha256"],
        "active": True,
        "original_case_sha256": "1" * 64,
        "bond_index": 5,
        "bond": 0.5,
    }
    manifest = {
        "corner_lineage": lineage,
        "case_path": case_record["path"],
        "case_file": case_record["path"],
    }
    packet = {
        "stage": {
            "kind": "completed_polish",
            "bond_index": 10,
            "bond": bond,
            "ca_in": case["physics"]["ca_in"],
            "bc_mode": "init",
        },
        "state": {**record(state), "format": "portable_file"},
        "meshes": [{**record(mesh), "stored_path": "mesh.fixture"}],
        "mesh_exchange": {"mesh.fixture": str(mesh)},
        "roundtrip": {"verified": True},
    }
    summary = {
        "status": "phase_completed",
        "scientific_status": "phase_checks_passed",
        "completion_reached": False,
        "phase_completion_reached": True,
        "problem": "finite_gas_bubble",
        "azimuthal_stability": False,
        "ca_in": case["physics"]["ca_in"],
        "bond": bond,
        "stationary_residual_linf": 1e-12,
        "lower_pressure_rms": 4e-7,
        "lower_flux": 0.02,
        "upper_flux": 0.02,
        "flux_absolute_error": 0.0,
        "gas_volume": volume,
        "surface_volume": volume,
        "volume_relative_error": 0.0,
        "volume_integral_relative_error": 0.0,
        "checks": dict.fromkeys(action.corner.CHECK_NAMES, True),
        "corner_lineage": lineage,
        "corner_refinement_active": True,
        "stationary_phase": {
            "stop_after_bond_index": 10,
            "attained_bond": bond,
            "case_target_bond": case["physics"]["bond"],
            "case_target_reached": False,
            "verified_checkpoint": {
                "bond_index": 10,
                "bond": bond,
                "resume_packet": "checkpoints/bond_010/resume.json",
            },
        },
    }
    ledger = tmp_path / "persistent-ledger"
    for name in ("actions", "grants", "events"):
        (ledger / name).mkdir(parents=True)
    (ledger / "lock").write_text("")
    prior = write(
        tmp_path / "prior.json",
        {"selected_scope_only": True, "updates": 22, "campaign_total": None, "no_refund": True},
    )
    totals = {
        "scope": "selected prior attempts; campaign total unknown",
        "campaign_total_known": False,
        "actual_updates": None,
        "remesh_attempts": None,
    }
    authority = write(
        tmp_path / "ledger-authority.json",
        {
            "schema": action.SCHEMA + "/ledger",
            "campaign_id": "software-fixture",
            "ledger_root": str(ledger),
            "prior_expenditure": [prior],
            "historical_totals": totals,
        },
    )
    component = {"head": "a" * 40, "commit": "a" * 40, "clean": True, "status": [], "sources": {}}
    environment = {
        "available": True,
        "commit": action.model.PYOOMPH_COMMIT,
        "url": "https://github.com/comphy-lab/pyoomph",
        "native_core": {"path": "/synthetic/not-loaded.so", "sha256": "b" * 64},
        "direct_url": {"vcs_info": {"vcs": "git", "commit_id": action.model.PYOOMPH_COMMIT}},
    }
    policy = {
        "schema": action.SCHEMA,
        "action_id": "software-action",
        "source_commit": component["head"],
        "driver_sha256": "c" * 64,
        "pyoomph_commit": action.model.PYOOMPH_COMMIT,
        "native_core_sha256": "b" * 64,
        "case": case_record,
        "packet": {},
        "summary": {},
        "parent_attempt_root": str(parent.parent),
        "output": str(tmp_path / "new-output"),
        "budget": {},
        "transfer": "native_remesher_default_interpolator",
        "polish": {"method": "single-entry-no-recovery", "relaxation": 0.75},
        "not_after_utc": "2099-01-01T00:00:00Z",
    }
    caps = dict.fromkeys(action.CAPS, 100)
    caps.update(remesh_attempts=1, native_solve_entries=1, checkpoint_calls=1, newton_allowance=7)
    grant = {
        "schema": action.SCHEMA + "/budget",
        "grant_id": "software-grant",
        "action_id": policy["action_id"],
        "scope": {},
        "remaining_new_allowances": caps,
        "ledger_authority": authority,
        "prior_expenditure": [prior],
        "historical_totals": totals,
        "not_after_utc": policy["not_after_utc"],
    }
    f = SimpleNamespace(
        case=case,
        component=component,
        environment=environment,
        parent=parent,
        ledger=ledger,
        manifest_path=parent / "run-manifest.json",
        manifest=manifest,
        packet_path=state.with_name("resume.json"),
        packet=packet,
        summary_path=parent / "summary.json",
        summary=summary,
        policy_path=tmp_path / "policy.json",
        policy=policy,
        grant_path=tmp_path / "grant.json",
        grant=grant,
    )

    def validate(path, selected, digest, **kwargs):
        if selected != f.case or digest != f.policy["case"]["sha256"]:
            raise action.Refusal("synthetic parent case mismatch")
        value = action.read_object(path)
        return {**value, "packet": record(path)}

    monkeypatch.setattr(
        action,
        "verify_source",
        lambda c: (
            "c" * 64
            if c == component and c["clean"]
            else (_ for _ in ()).throw(action.Refusal("source changed"))
        ),
    )
    monkeypatch.setattr(action.runner, "component_revision", lambda root=None: component)
    monkeypatch.setattr(action.runner, "pyoomph_revision", lambda: environment)
    monkeypatch.setattr(action.runner, "validate_restart", validate)
    monkeypatch.setattr(
        action.runner,
        "verify_restart_artifacts",
        lambda r: [
            action.bound({k: v[k] for k in ("path", "sha256")})
            for v in (r["packet"], r["parent_manifest"], r["state"], *r["meshes"])
        ],
    )
    sync(f)
    return f


def checked(f):
    return action.admit(f.policy_record, component=f.component, environment=f.environment)


def test_partial_completed_parent_is_accepted_without_consuming_or_mutating(contract):
    f = contract
    before = {str(p): p.read_bytes() for p in f.parent.rglob("*") if p.is_file()}
    d = checked(f)
    assert d["restart"]["stage"]["bond_index"] == 10
    assert d["restart"]["stage"]["bond"] != f.case["physics"]["bond"]
    assert d["native_authorised"] is False
    assert list((f.ledger / "actions").iterdir()) == []
    assert not Path(f.policy["output"]).exists()
    assert before == {str(p): p.read_bytes() for p in f.parent.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "damage",
    [
        "failed",
        "overall_complete",
        "false_gate",
        "pressure",
        "foreign_bond",
        "bool_index",
        "pending",
        "inactive",
    ],
)
def test_rejects_unqualified_or_foreign_parent(contract, damage):
    f = contract
    if damage == "failed":
        f.summary["status"] = "failed"
    elif damage == "overall_complete":
        f.summary["completion_reached"] = True
    elif damage == "false_gate":
        f.summary["checks"]["volume"] = False
    elif damage == "pressure":
        f.summary["lower_pressure_rms"] = 2e-6
    elif damage == "foreign_bond":
        f.packet["stage"]["bond"] = 1.56
    elif damage == "bool_index":
        f.packet["stage"]["bond_index"] = True
    elif damage == "pending":
        f.packet["stage"]["kind"] = "pending_polish"
    else:
        f.summary["corner_refinement_active"] = False
    sync(f)
    with pytest.raises(ValueError):
        checked(f)


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.5, None, "7"])
def test_rejects_nonpositive_noninteger_allowances(contract, value):
    contract.grant["remaining_new_allowances"]["newton_allowance"] = value
    sync(contract)
    with pytest.raises(ValueError):
        checked(contract)


@pytest.mark.parametrize(
    "damage",
    [
        "unknown_policy",
        "unknown_grant",
        "unknown_cap",
        "expiry",
        "grant_expiry",
        "source",
        "core",
        "transfer",
        "relaxation",
        "method",
        "unbound_history",
        "known_unknown_total",
        "retry",
    ],
)
def test_policy_and_grant_bindings(contract, damage):
    f = contract
    if damage == "unknown_policy":
        f.policy["surprise"] = True
    elif damage == "unknown_grant":
        f.grant["refund"] = True
    elif damage == "unknown_cap":
        f.grant["remaining_new_allowances"]["unbounded"] = 1
    elif damage == "expiry":
        f.policy["not_after_utc"] = "2000-01-01T00:00:00Z"
    elif damage == "grant_expiry":
        f.grant["not_after_utc"] = "2000-01-01T00:00:00Z"
    elif damage == "source":
        f.policy["source_commit"] = "d" * 40
    elif damage == "core":
        f.policy["native_core_sha256"] = "d" * 64
    elif damage == "transfer":
        f.policy["transfer"] = "analytic_pressure_replacement"
    elif damage == "relaxation":
        f.policy["polish"]["relaxation"] = True
    elif damage == "method":
        f.policy["polish"]["method"] = "old160/3-recovery"
    elif damage == "unbound_history":
        f.grant["prior_expenditure"] = []
    elif damage == "known_unknown_total":
        f.grant["historical_totals"]["campaign_total_known"] = True
    else:
        f.grant["remaining_new_allowances"]["native_solve_entries"] = 2
    sync(f)
    with pytest.raises(ValueError):
        checked(f)


@pytest.mark.parametrize(
    "raw", ["[]", "null", '{"a":1,"a":2}', '{"x":NaN}', '{"x":1e999}', "{broken"]
)
def test_bad_json_is_a_clean_refusal(contract, raw):
    contract.policy_path.write_text(raw)
    contract.policy_record = record(contract.policy_path)
    with pytest.raises(ValueError):
        checked(contract)


@pytest.mark.parametrize("target", ["source", "parent", "occupied", "alias", "relative"])
def test_output_boundaries(contract, target):
    f = contract
    if target == "source":
        f.policy["output"] = str(action.ROOT / "new")
    elif target == "parent":
        f.policy["output"] = str(f.parent.parent / "elsewhere")
    elif target == "occupied":
        Path(f.policy["output"]).mkdir()
    elif target == "relative":
        f.policy["output"] = "relative"
    else:
        alias = f.parent.parent.parent / "alias"
        alias.symlink_to(f.parent.parent, target_is_directory=True)
        f.policy["output"] = str(alias / "new")
    sync(f)
    with pytest.raises(ValueError):
        checked(f)


def test_metadata_cli_and_import_boundary(contract, capsys):
    f = contract
    before = list((f.ledger / "actions").iterdir())
    native_before = {
        name
        for name in sys.modules
        if any(part.startswith(("pyoomph", "_pyoomph")) for part in name.split("."))
    }
    assert (
        action.main(
            [
                "--policy",
                str(f.policy_path),
                "--policy-sha256",
                f.policy_record["sha256"],
                "--check",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["native_authorised"] is False
    assert before == list((f.ledger / "actions").iterdir())
    native_after = {
        name
        for name in sys.modules
        if any(part.startswith(("pyoomph", "_pyoomph")) for part in name.split("."))
    }
    assert native_after == native_before


def test_input_hash_drift_and_dirty_source(contract):
    f = contract
    f.summary_path.write_text("{}")
    with pytest.raises(ValueError):
        checked(f)
    sync(f)
    f.component["clean"] = False
    with pytest.raises(ValueError):
        checked(f)


def test_unknown_cli_and_missing_admission_refused_before_execution(contract):
    f = contract
    args = ["--policy", str(f.policy_path), "--policy-sha256", f.policy_record["sha256"]]
    assert action.main([*args, "--execute"]) == 2
    with pytest.raises(SystemExit):
        action.main([*args, "--check", "--unknown"])


@pytest.mark.parametrize(
    "deadline", [True, None, "2099-01-01T00:00:00+00:00", "20990101T000000Z", "2099-01-01Z"]
)
def test_deadline_requires_explicit_rfc3339_utc(contract, deadline):
    contract.policy["not_after_utc"] = deadline
    sync(contract)
    with pytest.raises(ValueError):
        checked(contract)


def test_hardlink_alias_and_immutable_history_drift(contract):
    import os

    f = contract
    alias = f.policy_path.with_name("hardlink-policy.json")
    os.link(f.policy_path, alias)
    with pytest.raises(ValueError):
        checked(f)
    alias.unlink()
    prior = Path(f.grant["prior_expenditure"][0]["path"])
    prior.write_text("history changed")
    with pytest.raises(ValueError):
        checked(f)


def test_real_source_guard_detects_driver_byte_and_revision_drift(contract, monkeypatch, tmp_path):
    root = tmp_path / "synthetic-source"
    driver = root / action.DRIVER
    driver.parent.mkdir(parents=True)
    driver.write_bytes(b"synthetic committed source")
    monkeypatch.setattr(action, "ROOT", root)
    monkeypatch.setattr(action.runner, "_git", lambda *args: b"synthetic committed source")
    assert REAL_VERIFY_SOURCE(contract.component) == action.digest(driver)
    driver.write_bytes(b"mutated source")
    with pytest.raises(ValueError):
        REAL_VERIFY_SOURCE(contract.component)
    driver.write_bytes(b"synthetic committed source")
    monkeypatch.setattr(
        action.runner,
        "component_revision",
        lambda root: {**contract.component, "status": ["dirty"]},
    )
    with pytest.raises(ValueError):
        REAL_VERIFY_SOURCE(contract.component)


def test_parent_alias_is_rejected_before_legacy_normalisation(contract, monkeypatch):
    f = contract
    alias = Path(f.packet["state"]["path"]).with_name("alias-state.fixture")
    alias.symlink_to(f.packet["state"]["path"])
    f.packet["state"]["path"] = str(alias)
    sync(f)

    def forbidden(*args, **kwargs):
        pytest.fail("alias reached the legacy resolver")

    monkeypatch.setattr(action.runner, "validate_restart", forbidden)
    with pytest.raises(ValueError):
        checked(f)


@pytest.mark.parametrize("key", list(action.LIFECYCLE_MINIMA))
def test_lifecycle_lower_floor_refused_before_claim(contract, key):
    contract.grant["remaining_new_allowances"][key] = action.LIFECYCLE_MINIMA[key] - 1
    sync(contract)
    with pytest.raises(ValueError):
        checked(contract)
    assert list((contract.ledger / "actions").iterdir()) == []


def test_missing_output_parent_refused_without_spend(contract):
    contract.policy["output"] = str(contract.policy_path.parent / "missing" / "output")
    sync(contract)
    with pytest.raises((ValueError, OSError)):
        checked(contract)
    assert list((contract.ledger / "actions").iterdir()) == []


def test_test_module_collection_does_not_change_import_finders():
    import subprocess

    code = """import importlib.abc,sys
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if any(p.startswith(('pyoomph','_pyoomph')) for p in fullname.split('.')): raise ImportError('denied')
sys.meta_path.insert(0,Guard())
before=list(sys.meta_path)
import test_paper_same_bond_admission,test_paper_same_bond_execution
assert sys.meta_path == before
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=Path(__file__).parent,
        env={**__import__("os").environ, "PYTHONPATH": str(action.ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_metadata_check_in_fresh_guarded_process(tmp_path):
    import subprocess

    code = """import importlib.abc,sys,tempfile,pathlib
class Guard(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if any(p.startswith(('pyoomph','_pyoomph')) for p in fullname.split('.')): raise ImportError('denied')
sys.meta_path.insert(0,Guard())
import pytest
sys.path.insert(0,str(pathlib.Path.cwd().parent))
from test_paper_same_bond_admission import contract,action
m=pytest.MonkeyPatch()
f=contract.__wrapped__(pathlib.Path(tempfile.mkdtemp(dir=sys.argv[1])),m)
assert action.main(['--policy',str(f.policy_path),'--policy-sha256',f.policy_record['sha256'],'--check'])==0
assert not any(any(p.startswith(('pyoomph','_pyoomph')) for p in n.split('.')) for n in sys.modules)
m.undo()
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(tmp_path)],
        cwd=Path(__file__).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
