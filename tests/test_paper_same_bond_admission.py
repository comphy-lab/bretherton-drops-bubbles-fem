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
            "attempt",
            "output_identity",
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
        "output": str(tmp_path / "new-runs/attempts/attempt-0001/runtime"),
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
    new_attempt = Path(policy["output"]).parent
    for name in ("base", "segments"):
        (new_attempt / name).mkdir(parents=True, exist_ok=True)
    environment["interpreter"] = {"executable": "/synthetic/python"}
    env_record = write(
        tmp_path / "environment.json",
        {
            "schema": "pyoomph-environment-v1",
            "compatible": True,
            "pyoomph": {
                "resolved_commit": action.model.PYOOMPH_COMMIT,
                "locked_commit": action.model.PYOOMPH_COMMIT,
                "core_sha256": "b" * 64,
            },
            "interpreter": {"path": "/synthetic/python"},
        },
    )
    launch_record = write(
        tmp_path / "launch.json",
        {
            "schema": "pyoomph-run-manifest-v1",
            "case": case_record,
            "case_id": case["case_id"],
            "fem_commit": component["head"],
            "pyoomph_commit": action.model.PYOOMPH_COMMIT,
            "core_sha256": "b" * 64,
            "runner": {"path": str(action.ROOT / action.DRIVER), "sha256": "c" * 64},
            "environment_receipt": env_record,
        },
    )
    policy["attempt"] = write(
        new_attempt / "attempt.json",
        {
            "schema": "pyoomph-attempt-v1",
            "attempt_id": new_attempt.name,
            "created_at": "2026-01-01T00:00:00Z",
            "manifest": launch_record,
        },
    )
    policy["output_identity"] = {
        "mode": "absent",
        "parent": action.directory_identity(new_attempt),
        "directory": None,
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


def rebind_attempt(f, *, attempt=None, launch=None, receipt=None, path=None):
    """Rehash every enclosing record after one deliberate metadata change."""
    old_path = Path(f.policy["attempt"]["path"])
    attempt = action.read_object(old_path) if attempt is None else attempt
    launch_path = Path(attempt["manifest"]["path"])
    launch = action.read_object(launch_path) if launch is None else launch
    receipt_path = Path(launch["environment_receipt"]["path"])
    receipt = action.read_object(receipt_path) if receipt is None else receipt
    launch["environment_receipt"] = write(receipt_path, receipt)
    attempt["manifest"] = write(launch_path, launch)
    f.policy["attempt"] = write(old_path if path is None else path, attempt)
    return sync(f)


def fresh_standard_attempt(f, directory=None):
    """Move only the proposed attempt; retain action/grant and spent ledger."""
    old = Path(f.policy["attempt"]["path"])
    directory = old.parent.with_name("attempt-0002") if directory is None else directory
    for name in ("base", "segments"):
        (directory / name).mkdir(parents=True)
    attempt = action.read_object(old)
    attempt["attempt_id"] = directory.name
    f.policy["attempt"] = write(directory / "attempt.json", attempt)
    f.policy["output"] = str(directory / "runtime")
    f.policy["output_identity"] = {
        "mode": "absent",
        "parent": action.directory_identity(directory),
        "directory": None,
    }
    return sync(f)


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
def test_output_boundaries(contract, target, monkeypatch):
    f = contract
    if target == "source":
        synthetic_root = f.policy_path.parent / "synthetic-source"
        monkeypatch.setattr(action, "ROOT", synthetic_root)
        fresh_standard_attempt(f, synthetic_root / "runs/attempts/attempt-0002")
        attempt = action.read_object(Path(f.policy["attempt"]["path"]))
        launch = action.read_object(Path(attempt["manifest"]["path"]))
        launch["runner"]["path"] = str(synthetic_root / action.DRIVER)
        rebind_attempt(f, launch=launch)
        message = "output must be separate from source and the entire prior attempt"
    elif target == "parent":
        fresh_standard_attempt(f, f.parent.parent / "nested/attempts/attempt-0002")
        message = "output must be separate from source and the entire prior attempt"
    elif target == "occupied":
        Path(f.policy["output"]).mkdir()
        message = "absent output identity was reused"
    elif target == "relative":
        f.policy["output"] = "relative"
        message = "paths must be canonical absolute paths"
    else:
        alias = f.parent.parent.parent / "alias"
        alias.symlink_to(f.parent.parent, target_is_directory=True)
        f.policy["output"] = str(alias / "new")
        message = "path aliases and symlinks are forbidden"
    sync(f)
    with pytest.raises(action.Refusal, match=message):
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
    declaration = checked(contract)
    directory = Path(contract.policy["output"]).parent
    directory.rename(directory.with_name("retained-attempt"))
    with pytest.raises(FileNotFoundError, match="attempt-0001"):
        action.claim_output(
            Path(contract.policy["output"]),
            declaration["policy"]["output_identity"],
            {},
        )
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


@pytest.mark.parametrize("damage", ["missing_case", "missing_out", "wrong_case", "wrong_out"])
def test_execute_selectors_refuse_before_dispatch(contract, monkeypatch, damage):
    f = contract
    monkeypatch.setattr(
        action, "execute", lambda *a, **k: pytest.fail("selectors reached dispatch")
    )
    args = [
        "--policy",
        str(f.policy_path),
        "--policy-sha256",
        f.policy_record["sha256"],
        "--execute",
        "--admission",
        "/unused",
        "--admission-sha256",
        "0" * 64,
    ]
    if damage != "missing_case":
        args += [f.policy["case"]["path"] if damage != "wrong_case" else str(f.policy_path)]
    if damage != "missing_out":
        args += [
            "--out",
            f.policy["output"] if damage != "wrong_out" else str(f.policy_path.parent / "wrong"),
        ]
    assert action.main(args) == 2
    assert list((f.ledger / "actions").iterdir()) == []


def test_standard_precreated_runtime_check_is_readonly(contract):
    f = contract
    output = Path(f.policy["output"])
    output.mkdir()
    f.policy["output_identity"] = {
        "mode": "precreated_empty",
        "parent": action.directory_identity(output.parent),
        "directory": action.directory_identity(output, timestamps=True),
    }
    sync(f)
    before = output.stat()
    assert (
        action.main(
            [
                f.policy["case"]["path"],
                "--out",
                str(output),
                "--policy",
                str(f.policy_path),
                "--policy-sha256",
                f.policy_record["sha256"],
                "--check",
            ]
        )
        == 0
    )
    assert not list(output.iterdir()) and output.stat().st_ino == before.st_ino


def test_changed_runtime_identity_and_foreign_attempt_refused(contract):
    f = contract
    output = Path(f.policy["output"])
    output.mkdir()
    f.policy["output_identity"] = {
        "mode": "precreated_empty",
        "parent": action.directory_identity(output.parent),
        "directory": action.directory_identity(output, timestamps=True),
    }
    sync(f)
    output.rename(output.with_name("old-runtime"))
    output.mkdir()
    with pytest.raises(
        action.Refusal, match="helper runtime is occupied/reused or its identity changed"
    ):
        checked(f)


def test_correct_execute_selectors_bind_dispatch(contract, monkeypatch):
    f = contract
    seen = []
    monkeypatch.setattr(action, "execute", lambda d, a: seen.append((d, a)))
    assert (
        action.main(
            [
                f.policy["case"]["path"],
                "--out",
                f.policy["output"],
                "--policy",
                str(f.policy_path),
                "--policy-sha256",
                f.policy_record["sha256"],
                "--execute",
                "--admission",
                "/bound-later",
                "--admission-sha256",
                "d" * 64,
            ]
        )
        == 0
    )
    assert len(seen) == 1 and seen[0][0]["policy"]["case"] == f.policy["case"]
    assert not Path(f.policy["output"]).exists()


@pytest.mark.parametrize("damage", ["occupied", "unowned", "foreign_attempt"])
def test_standard_runtime_rejects_foreign_or_unowned_data(contract, damage, monkeypatch):
    f = contract
    out = Path(f.policy["output"])
    out.mkdir()
    if damage == "occupied":
        (out / "owned.txt").write_text("retain")
    f.policy["output_identity"] = {
        "mode": "precreated_empty",
        "parent": action.directory_identity(out.parent),
        "directory": action.directory_identity(out, timestamps=True),
    }
    if damage == "unowned":
        uid = action.os.geteuid()
        monkeypatch.setattr(action.os, "geteuid", lambda: uid + 1)
        message = "attempt/output directory is not owned by the current user"
    elif damage == "occupied":
        message = "helper runtime is occupied/reused or its identity changed"
    if damage == "foreign_attempt":
        other = out.parent.parent / "foreign"
        other.mkdir()
        (other / "base").mkdir()
        (other / "segments").mkdir()
        data = action.read_object(Path(f.policy["attempt"]["path"]))
        data["attempt_id"] = "foreign"
        f.policy["attempt"] = write(other / "attempt.json", data)
        f.policy["output_identity"]["parent"] = action.directory_identity(other)
        message = "output must be this exact standard attempt runtime"
    sync(f)
    before = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    with pytest.raises(action.Refusal, match=message):
        checked(f)
    assert before == {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    assert list((f.ledger / "actions").iterdir()) == []


def test_attempt_hash_damage_is_independent_of_runtime_identity(contract):
    f = contract
    checked(f)
    f.policy["attempt"]["sha256"] = "0" * 64
    sync(f)
    with pytest.raises(action.Refusal, match="bound input bytes changed"):
        checked(f)


@pytest.mark.parametrize(
    "field",
    [
        "schema",
        "case",
        "case_id",
        "fem_commit",
        "pyoomph_commit",
        "core_sha256",
        "runner.path",
        "runner.sha256",
    ],
)
def test_each_launch_binding_refuses_independently(contract, field):
    f = contract
    checked(f)
    attempt = action.read_object(Path(f.policy["attempt"]["path"]))
    launch = action.read_object(Path(attempt["manifest"]["path"]))
    if field == "case":
        launch["case"] = write(f.policy_path.with_name("foreign-case.json"), f.case)
    elif field.startswith("runner."):
        launch["runner"][field.split(".")[1]] = "foreign"
    else:
        launch[field] = "foreign"
    rebind_attempt(f, launch=launch)
    with pytest.raises(
        action.Refusal,
        match="attempt launch manifest differs from exact case/source/driver/environment",
    ):
        checked(f)


@pytest.mark.parametrize(
    "field",
    ["schema", "compatible", "resolved_commit", "locked_commit", "core_sha256", "interpreter"],
)
def test_each_environment_binding_refuses_independently(contract, field):
    f = contract
    checked(f)
    attempt = action.read_object(Path(f.policy["attempt"]["path"]))
    launch = action.read_object(Path(attempt["manifest"]["path"]))
    receipt = action.read_object(Path(launch["environment_receipt"]["path"]))
    if field in {"resolved_commit", "locked_commit", "core_sha256"}:
        receipt["pyoomph"][field] = "foreign"
    elif field == "interpreter":
        receipt["interpreter"]["path"] = "/synthetic/other-python"
    else:
        receipt[field] = False if field == "compatible" else "foreign"
    rebind_attempt(f, receipt=receipt)
    with pytest.raises(
        action.Refusal,
        match="attempt environment receipt differs from selected interpreter/core pin",
    ):
        checked(f)


@pytest.mark.parametrize("field", ["pyoomph", "interpreter"])
@pytest.mark.parametrize("value", [None, [], "malformed"])
def test_environment_subobjects_refuse_cleanly_in_admission_and_cli(contract, field, value, capsys):
    f = contract
    checked(f)
    attempt = action.read_object(Path(f.policy["attempt"]["path"]))
    launch = action.read_object(Path(attempt["manifest"]["path"]))
    receipt = action.read_object(Path(launch["environment_receipt"]["path"]))
    receipt[field] = value
    rebind_attempt(f, receipt=receipt)
    message = "attempt environment pyoomph/interpreter records must be objects"
    with pytest.raises(action.Refusal, match=message):
        checked(f)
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
        == 2
    )
    error = capsys.readouterr().err
    assert error.strip() == "Refusal: " + message


@pytest.mark.parametrize(
    "value,message",
    [
        ("malformed", "attempt creation timestamp is malformed"),
        ("2026-01-01T00:00:00", "attempt creation timestamp is not a past UTC instant"),
        ("2026-01-01T00:00:00+01:00", "attempt creation timestamp is not a past UTC instant"),
        ("9999-01-01T00:00:00Z", "attempt creation timestamp is not a past UTC instant"),
    ],
)
def test_attempt_timestamps_refuse_independently(contract, value, message):
    f = contract
    checked(f)
    attempt = action.read_object(Path(f.policy["attempt"]["path"]))
    attempt["created_at"] = value
    rebind_attempt(f, attempt=attempt)
    with pytest.raises(action.Refusal, match=message):
        checked(f)


@pytest.mark.parametrize("directory", ["base", "segments"])
def test_attempt_history_refuses_independently(contract, directory):
    f = contract
    checked(f)
    (Path(f.policy["attempt"]["path"]).parent / directory / "history").write_text("retain")
    rebind_attempt(f)
    with pytest.raises(
        action.Refusal, match="standard attempt already contains run/segment history"
    ):
        checked(f)


def test_attempt_parent_identity_refuses_independently(contract):
    f = contract
    checked(f)
    f.policy["output_identity"]["parent"]["inode"] += 1
    sync(f)
    with pytest.raises(action.Refusal, match="attempt directory identity changed"):
        checked(f)


@pytest.mark.parametrize("field", ["filename", "attempt_id", "layout", "schema"])
def test_attempt_layout_refuses_independently(contract, field):
    f = contract
    checked(f)
    old = Path(f.policy["attempt"]["path"])
    attempt = action.read_object(old)
    if field == "filename":
        path = old.with_name("foreign.json")
    elif field == "layout":
        directory = f.policy_path.parent / "not-attempts" / old.parent.name
        fresh_standard_attempt(f, directory)
        path = directory / "attempt.json"
    else:
        attempt["attempt_id" if field == "attempt_id" else "schema"] = "foreign"
        path = old
    rebind_attempt(f, attempt=attempt, path=path)
    with pytest.raises(
        action.Refusal, match="attempt identity/path differs from standard helper contract"
    ):
        checked(f)
