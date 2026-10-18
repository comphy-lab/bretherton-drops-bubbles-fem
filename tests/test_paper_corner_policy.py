"""Private-policy and source-boundary software tests; no native state is read."""

import copy
import json
from pathlib import Path

import pytest

from problems import paper_bubble as model
from runners import paper_corner_transition as transition
from runners import run_paper_case as runner

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "validation/herradaEtAl_paper_model/cases"
BASE = "2bcf738d5b73f4c9d0f85969f3743f0eaca11b6e"


def test_closed_ast_pair_accepts_declared_change_and_refuses_any_extra_model_change():
    original = runner._git(ROOT, "show", f"{BASE}:problems/paper_bubble.py")
    current = (ROOT / "problems/paper_bubble.py").read_bytes()
    assert runner._corner_source_contract(original, current, BASE)
    changed = current.replace(b"stage_limit = min(40,", b"stage_limit = min(41,", 1)
    assert changed != current
    with pytest.raises(ValueError, match="exact closed"):
        runner._corner_source_contract(original, changed, BASE)
    with pytest.raises(ValueError, match="exact closed"):
        runner._corner_source_contract(original + b"\nextra = True\n", current, BASE)


def test_closed_pair_refuses_original_mesh_change(tmp_path, monkeypatch):
    original = runner._git(ROOT, "show", f"{BASE}:problems/paper_bubble.py")
    current = (ROOT / "problems/paper_bubble.py").read_bytes()
    path = tmp_path / "problems/paper_mesh.py"
    path.parent.mkdir()
    path.write_bytes((ROOT / "problems/paper_mesh.py").read_bytes() + b"\nextra = True\n")
    actual_git = runner._git
    monkeypatch.setattr(runner, "_git", lambda _root, *args: actual_git(ROOT, *args))
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="exact closed"):
        runner._corner_source_contract(original, current, BASE)


@pytest.fixture
def source_pair(monkeypatch):
    added = {"runners/paper_corner_transition.py", "runners/paper_corner_source_contract.py"}
    paths = set(runner.METHOD_FILES) | {
        str(path.relative_to(ROOT)) for path in (ROOT / "problems").glob("*.py")}
    original = {name: runner._git(ROOT, "show", f"{BASE}:{name}") for name in paths - added}
    current = {name: (ROOT / name).read_bytes() for name in paths}

    def revision(raws, commit):
        return {"head": commit, "commit": commit, "clean": True, "status": [], "sources": {
            name: {"sha256": runner.hashlib.sha256(raw).hexdigest(),
                   "committed_sha256": runner.hashlib.sha256(raw).hexdigest(), "committed_matches": True}
            for name, raw in raws.items()}}

    parent = {"component_commit": BASE, "component": revision(original, BASE)}
    child = revision(current, "4" * 40)

    def git(_root, *args):
        if args == ("merge-base", "--is-ancestor", BASE, child["head"]):
            return b""
        if len(args) == 2 and args[0] == "show":
            commit, relative = args[1].split(":", 1)
            return (original if commit == BASE else current).get(relative)
        raise AssertionError(f"unexpected Git operation: {args}")

    monkeypatch.setattr(runner, "_git", git)
    return parent, child


def test_source_transition_grant_is_explicit_and_inventory_closed(source_pair):
    parent, child = source_pair
    with pytest.raises(ValueError, match="inventory"):
        runner._parent_source_contract(parent, child)
    result = runner._parent_source_contract(parent, child, corner_transition=True)
    assert result["corner_transition"] is True
    assert "polish_confined_state" in result["unchanged_nodes"]
    child["sources"]["runners/unaccounted.py"] = {}
    with pytest.raises(ValueError, match="inventory"):
        runner._parent_source_contract(parent, child, corner_transition=True)


@pytest.mark.parametrize("side", ["parent", "current"])
def test_transition_keeps_git_blob_proofs(source_pair, side):
    parent, child = source_pair
    revision = parent["component"] if side == "parent" else child
    revision["sources"]["problems/paper_bubble.py"]["committed_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="established by Git"):
        runner._parent_source_contract(parent, child, corner_transition=True)


@pytest.fixture
def policy_bundle(tmp_path, monkeypatch):
    def write(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))
        return {"path": str(path), "sha256": runner.sha256_file(path)}

    original = model.read_case(CASES / "h15-bo1p56.json")
    target = model.read_case(CASES / "h15-bo1p56-corner-q4.json")
    original_record = write(tmp_path / "original-case.json", original)
    target_record = write(tmp_path / "target-case.json", target)
    runtime = tmp_path / "parent"
    manifest = write(runtime / "run-manifest.json", {"software_fixture": True})
    packet = write(runtime / "checkpoints/bond_005/resume.json", {"software_fixture": True})
    state = write(runtime / "checkpoints/bond_005/state.dump", {"software_fixture": "not native"})
    state["format"] = "portable_file"
    mesh = write(runtime / "checkpoints/bond_005/mesh.msh", {"software_fixture": "not mesh"})
    mesh["stored_path"] = "mesh.msh"
    stage = {"kind": "completed_polish", "bond_index": 5, "bond": 0.5,
             "ca_in": original["physics"]["ca_in"], "bc_mode": "init"}
    restart = {"packet": packet, "parent_manifest": manifest, "state": state,
               "meshes": [mesh], "stage": stage, "case_sha256": original_record["sha256"],
               "compatibility": {"parent_commit": "1" * 40}}
    volume = model.case_geometry(original).volume
    summary = {"status": "phase_completed", "scientific_status": "phase_checks_passed",
        "phase_completion_reached": True, "completion_reached": False,
        "problem": "finite_gas_bubble", "azimuthal_stability": False, "ca_in": 0.02, "bond": 0.5,
        "checks": dict.fromkeys(transition.CHECK_NAMES, True),
        "stationary_residual_linf": 1e-10, "lower_pressure_rms": 5e-7,
        "lower_flux": 0.01, "upper_flux": 0.01, "flux_absolute_error": 0.0,
        "gas_volume": volume, "surface_volume": volume, "volume_relative_error": 0.0,
        "stationary_phase": {"stop_after_bond_index": 5, "attained_bond": 0.5,
            "case_target_bond": original["physics"]["bond"], "case_target_reached": False,
            "verified_checkpoint": {"bond_index": 5, "bond": 0.5,
                "resume_packet": "checkpoints/bond_005/resume.json"}}}
    summary_record = write(runtime / "summary.json", summary)
    component = {"commit": "2" * 40}
    environment = {"commit": model.PYOOMPH_COMMIT, "native_core": {"sha256": "3" * 64}}
    policy = {"schema": transition.LINEAGE_SCHEMA, "original_case": original_record,
        "target_case": target_record, "parent_source_commit": "1" * 40,
        "current_source_commit": component["commit"], "pyoomph_commit": environment["commit"],
        "native_core_sha256": environment["native_core"]["sha256"],
        "bond_index": 5, "bond": 0.5, "summary": summary_record,
        **{key: restart[key] for key in ("packet", "parent_manifest", "state", "meshes")}}
    policy = copy.deepcopy(policy)
    policy_path = tmp_path / "policy.json"
    write(policy_path, policy)
    calls = []

    def validate_restart(packet_path, case, digest, **options):
        calls.append(options)
        assert Path(packet_path) == Path(packet["path"])
        assert case == original and digest == original_record["sha256"]
        return copy.deepcopy(restart)

    monkeypatch.setattr(runner, "validate_restart", validate_restart)

    def prepare(*, stop=5, digest=None):
        return transition.prepare_transition(Path(packet["path"]), policy_path,
            digest or runner.sha256_file(policy_path), target, target_record["sha256"],
            component=component, environment=environment, stop_index=stop)

    return {"prepare": prepare, "policy": policy, "path": policy_path, "write": write,
            "calls": calls, "target": target, "restart": restart, "summary": summary}


def test_policy_requires_explicit_source_transition_mode_and_rechecks_bytes(policy_bundle):
    bundle = policy_bundle
    admitted = bundle["prepare"]()
    assert bundle["calls"][0]["corner_transition"] is True
    assert bundle["calls"][0]["azimuthal_stability"] is False
    assert transition.verify_transition(admitted, bundle["target"])
    Path(admitted["restart"]["state"]["path"]).write_bytes(b"changed software fixture")
    with pytest.raises(ValueError, match="digest mismatch"):
        transition.verify_transition(admitted, bundle["target"])


@pytest.mark.parametrize("field", ["packet", "parent_manifest", "state", "meshes", "summary",
    "parent_source_commit", "current_source_commit", "pyoomph_commit", "native_core_sha256",
    "original_case", "target_case", "bond_index", "bond"])
def test_policy_substitution_refuses(policy_bundle, field):
    bundle = policy_bundle
    if isinstance(bundle["policy"][field], dict):
        bundle["policy"][field]["sha256"] = "0" * 64
    elif field == "meshes":
        bundle["policy"][field] = []
    else:
        bundle["policy"][field] = "wrong"
    bundle["write"](bundle["path"], bundle["policy"])
    with pytest.raises(ValueError):
        bundle["prepare"]()


@pytest.mark.parametrize("stop", [None, 4, 6, True])
def test_transition_cannot_advance_or_replay_gravity_stages(policy_bundle, stop):
    with pytest.raises(ValueError):
        policy_bundle["prepare"](stop=stop)


def test_policy_hash_is_bound_independently_of_its_content(policy_bundle):
    with pytest.raises(ValueError, match="digest mismatch"):
        policy_bundle["prepare"](digest="0" * 64)


def test_failed_parent_cannot_use_its_completed_packet(policy_bundle):
    bundle = policy_bundle
    bundle["summary"]["lower_pressure_rms"] = 1.2e-6
    bundle["policy"]["summary"] = bundle["write"](
        Path(bundle["policy"]["summary"]["path"]), bundle["summary"])
    bundle["write"](bundle["path"], bundle["policy"])
    with pytest.raises(ValueError, match="failed numerical qualification"):
        bundle["prepare"]()


def test_variant_cannot_start_native_without_a_transition_or_qualified_parent(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "component_revision", lambda: {"head": "a" * 40,
        "commit": "a" * 40, "clean": True})
    monkeypatch.setattr(runner, "pyoomph_revision", dict)
    monkeypatch.setattr(runner, "require_pinned_environment", lambda value: None)
    def forbidden(*args, **kwargs):
        raise AssertionError("native execution attempted before admission")
    monkeypatch.setattr(runner, "run_model", forbidden)
    output = tmp_path / "output"
    with pytest.raises(SystemExit) as error:
        runner.main([str(CASES / "h15-bo1p56-corner-q4.json"), "--out", str(output)])
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("field", ["original_case", "target_case", "summary", "packet", "parent_manifest", "state"])
@pytest.mark.parametrize("value", [None, [], True])
def test_malformed_policy_records_refuse_cleanly(policy_bundle, field, value):
    bundle = policy_bundle
    bundle["policy"][field] = value
    bundle["write"](bundle["path"], bundle["policy"])
    with pytest.raises(ValueError, match="requires an object"):
        bundle["prepare"]()


def test_bound_json_parses_the_bytes_it_hashed(tmp_path, monkeypatch):
    path = tmp_path / "bound.json"
    path.write_text('{"selected":"original"}')
    digest = runner.sha256_file(path)
    read = Path.read_bytes

    def read_then_change(candidate):
        raw = read(candidate)
        if candidate == path:
            path.write_text('{"selected":"changed after read"}')
        return raw

    with monkeypatch.context() as guarded:
        guarded.setattr(Path, "read_bytes", read_then_change)
        _, result = transition._read_bound_json({"path": str(path), "sha256": digest})
    assert result == {"selected": "original"}
    with pytest.raises(ValueError, match="digest mismatch"):
        transition._read_bound_json({"path": str(path), "sha256": digest})


def test_native_measure_failure_keeps_the_failed_pressure_number(policy_bundle, monkeypatch):
    from types import SimpleNamespace

    case = policy_bundle["target"]
    volume = model.case_geometry(case).volume
    values = {("area", "liquid/lower"): 1.0, ("pressure_squared", "liquid/lower"): (1.2e-6)**2,
              ("flux", "liquid/lower"): 0.01, ("flux", "liquid/upper"): 0.01,
              ("volume", "gas"): volume, ("surface_volume", "liquid/interface"): volume}
    monkeypatch.setattr(model, "_stationary_residual", lambda problem: 1e-12)
    problem = SimpleNamespace(observable=lambda name, domain: values[(name, domain)])
    result = transition._native_measures(problem, case)
    assert result["lower_pressure_rms"] == 1.2e-6
    assert result["checks"]["lower_static_pressure"] is False
    with pytest.raises(ValueError, match="refined target failed"):
        transition._require_native_checks(result, "refined target")
    values[("pressure_squared", "liquid/lower")] = float("nan")
    invalid = transition._native_measures(problem, case)
    assert invalid["lower_pressure_squared_integral"] is None
    assert invalid["invalid_measures"]["lower_pressure_squared_integral"] == "nan"
    assert not any(invalid["checks"].values())
    json.dumps(invalid, allow_nan=False)


def test_portable_mesh_receipt_binds_new_bytes_and_refuses_unchanged_or_missing_mesh(tmp_path):
    directory = tmp_path / "checkpoints/bond_005"
    directory.mkdir(parents=True)
    mesh = directory / "new.msh"
    mesh.write_bytes(b"synthetic mesh; no native data")
    record = {"path": str(mesh), "sha256": runner.sha256_file(mesh)}
    packet = directory / "resume.json"
    packet.write_text(json.dumps({"meshes": [record], "roundtrip": {"layout": {"ndof": 12}}}))
    checkpoint = {"resume_packet": str(packet.relative_to(tmp_path))}
    restart = {"meshes": [{"path": "synthetic old mesh", "sha256": "0" * 64}]}
    result = transition._portable_mesh_evidence(tmp_path, checkpoint, restart)
    assert result["regenerated_meshes"] == [record]
    assert result["mesh_bytes_changed"] is True
    assert result["native_layout"] == {"ndof": 12}
    with pytest.raises(ValueError, match="did not change"):
        transition._portable_mesh_evidence(tmp_path, checkpoint, {"meshes": [record]})
    mesh.write_bytes(b"changed after checkpoint")
    with pytest.raises(ValueError, match="digest mismatch"):
        transition._portable_mesh_evidence(tmp_path, checkpoint, restart)
