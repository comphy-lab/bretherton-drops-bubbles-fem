"""Stationary restart orchestration and refusal tests; no native solve executes."""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
import os
import shutil
import struct
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from problems import paper_bubble
from runners import run_paper_case as runner

ROOT = Path(__file__).resolve().parents[1]


def fixture_git(root, *args):
    """Keep disposable fixture commands independent of the caller's Git context."""
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("GIT_")}
    environment.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    return subprocess.check_output(["git", "-C", str(root),
        "-c", "user.name=Software Fixture", "-c", "user.email=fixture@example.invalid",
        "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args],
        env=environment)


def dump_header(reference, *, marker="init", payload=b"software fixture: no native fields"):
    def integer(number):
        return number.to_bytes(8, "little", signed=True)

    def string(value):
        return integer(len(value)) + value.encode("ascii")

    return (string("pyoomph_dump") + string("0.1.6") + string("global")
            + struct.pack("<d", 8.0) + integer(9) + integer(0) + integer(6)
            + integer(1) + string(reference) + integer(1) + integer(2)
            + payload + integer(1) + string(marker) + integer(0) + integer(0)
            + string("EOF_pyoomph"))


@pytest.fixture(scope="session")
def source_lineage(tmp_path_factory):
    """Actual temporary Git ancestry for software fixtures, never production custody."""
    root = tmp_path_factory.mktemp("stationary-source-fixture")
    paths = sorted(set(runner.METHOD_FILES) | {
        str(path.relative_to(ROOT)) for path in (ROOT / "problems").glob("*.py")})
    old_reason = None
    for relative in paths:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = (ROOT / relative).read_bytes()
        if relative == "problems/paper_bubble.py":
            damping = b"                    self.relaxation = 1.0\n"
            if raw.count(damping) != 1:
                old_reason = "quality-remesh damping assignment is not unique"
            else:
                old = raw.replace(damping, b"")
                if runner._physics_contract(old) == runner._physics_contract(raw):
                    old_reason = "damping mutation leaves the physics contract unchanged"
                else:
                    raw = old
        path.write_bytes(raw)
    (root / ".gitignore").write_text("__pycache__/\n.pytest_cache/\n")

    def git(*args):
        # Scope deterministic fixture identity and disabled hooks/signing to this
        # disposable data repository; production commit controls are unchanged.
        return fixture_git(root, *args)

    git("init", "--quiet")
    assert Path(git("rev-parse", "--absolute-git-dir").decode().strip()) == root / ".git"
    git("add", ".")
    git("commit", "--quiet", "-m", "Record baseline software fixture")
    old_commit = git("rev-parse", "HEAD").decode().strip() if old_reason is None else None
    for relative in paths:
        shutil.copyfile(ROOT / relative, root / relative)
    git("add", ".")
    git("commit", "--quiet", "--allow-empty", "-m", "Record current software fixture")
    parent_commit = git("rev-parse", "HEAD").decode().strip()
    with (root / "runners/run_paper_case.py").open("a") as stream:
        stream.write("\n# Compatible software fixture descendant.\n")
    model = root / "problems/paper_bubble.py"
    lines = model.read_text().splitlines(keepends=True)
    function = next(node for node in ast.parse(model.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "run_model")
    lines.insert(function.end_lineno, "    pass  # Unreachable compatible orchestration change.\n")
    model.write_text("".join(lines))
    git("add", ".")
    git("commit", "--quiet", "-m", "Record compatible software descendant")
    return SimpleNamespace(root=root, old_commit=old_commit, old_reason=old_reason,
                           commit=parent_commit, head=git("rev-parse", "HEAD").decode().strip())


@pytest.fixture
def restart_bundle(tmp_path, monkeypatch, source_lineage):
    """Real Git source identity with synthetic dump/environment; software evidence only."""
    # runner._git must read the disposable repository even when called from a hook.
    for key in list(os.environ):
        if key.startswith("GIT_"):
            monkeypatch.delenv(key)
    case_path = ROOT / "validation/herradaEtAl_paper_model/cases/h15-bo1p56.json"
    case = paper_bubble.read_case(case_path)
    current = runner.component_revision(source_lineage.root)
    parent_commit = source_lineage.commit
    source_records = {}
    for relative in current["sources"]:
        raw = runner._git(source_lineage.root, "show", f"{parent_commit}:{relative}")
        assert raw is not None
        digest = hashlib.sha256(raw).hexdigest()
        source_records[relative] = {"sha256": digest, "committed_sha256": digest,
                                    "committed_matches": True}
    component = {"commit": parent_commit, "head": parent_commit, "clean": True,
                 "status": [], "sources": source_records}
    environment = {"available": True, "version": "software_standin",
        "commit": paper_bubble.PYOOMPH_COMMIT, "url": "https://github.com/comphy-lab/pyoomph",
        "direct_url": {"vcs_info": {"vcs": "git", "commit_id": paper_bubble.PYOOMPH_COMMIT}},
        "native_core": {"path": "software-native-core.so", "sha256": "3" * 64}}
    attempt = tmp_path / "parent-attempt"
    runtime = attempt / "runtime"
    state = runtime / "polish/bond_018/before.dump"
    state.parent.mkdir(parents=True)
    reference = "runtime/solver/_gmsh/PaperTwoPhaseMesh_REMESH_000001.msh"
    mesh = attempt / reference
    mesh.parent.mkdir(parents=True)
    mesh.write_bytes(b"Gmsh software fixture only")
    state.write_bytes(dump_header(reference))
    retained_case = attempt / "case.json"
    retained_case.write_bytes(case_path.read_bytes())
    manifest = {"schema": "pyoomph-runner-manifest-v1", "component_commit": parent_commit,
                "component": component, "pyoomph": copy.deepcopy(environment), "case_id": case["case_id"],
                "case_path": str(retained_case), "case_file": str(retained_case),
                "case_sha256": runner.sha256_file(retained_case),
                "case_fields_used": paper_bubble.CASE_FIELDS_USED, "azimuthal_stability": True}
    manifest_path = runtime / runner.MANIFEST
    manifest_path.write_text(json.dumps(manifest))
    packet = {"schema": runner.RESUME_SCHEMA,
        "parent_manifest": {"path": str(manifest_path), "sha256": runner.sha256_file(manifest_path)},
        "case_sha256": runner.sha256_file(retained_case), "azimuthal_stability": True,
        "state": {"path": str(state), "sha256": runner.sha256_file(state), "format": "memory_snapshot"},
        "mesh_reference_base": str(attempt),
        "meshes": [{"stored_path": reference, "path": str(mesh), "sha256": runner.sha256_file(mesh)}],
        "stage": {"kind": "pending_polish", "bond_index": 9,
                  "bond": paper_bubble.stationary_bond_schedule(case)[9],
                  "ca_in": 0.02, "bc_mode": "init"}}
    packet_path = tmp_path / "resume.json"
    packet_path.write_text(json.dumps(packet))
    monkeypatch.setattr(runner, "component_revision", lambda: copy.deepcopy(current))
    monkeypatch.setattr(runner, "pyoomph_revision", lambda: copy.deepcopy(environment))
    monkeypatch.setattr(runner, "ROOT", source_lineage.root)

    def no_native(*args, **kwargs):
        raise AssertionError("software restart tests must never execute native solves")

    monkeypatch.setattr(runner, "run_model", no_native)
    return SimpleNamespace(case=case, case_path=retained_case, current=current,
        environment=environment, manifest=manifest, manifest_path=manifest_path,
        packet=packet, packet_path=packet_path, state=state, mesh=mesh,
        parent_commit=parent_commit, source_lineage=source_lineage)


def admit(bundle):
    return runner.validate_restart(bundle.packet_path, bundle.case,
        runner.sha256_file(bundle.case_path), component=bundle.current,
        environment=bundle.environment, azimuthal_stability=True)


def write_packet(bundle):
    bundle.packet_path.write_text(json.dumps(bundle.packet))


def rewrite_parent(bundle):
    bundle.manifest_path.write_text(json.dumps(bundle.manifest))
    bundle.packet["parent_manifest"]["sha256"] = runner.sha256_file(bundle.manifest_path)
    write_packet(bundle)


def test_fixture_git_context_cannot_mutate_a_foreign_repository(tmp_path, monkeypatch):
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("Foreign repository must stay unchanged.\n")
    fixture_git(foreign, "init", "--quiet")
    fixture_git(foreign, "add", ".")
    fixture_git(foreign, "commit", "--quiet", "-m", "Record foreign fixture")
    (foreign / "staged.txt").write_text("Keep this staging state.\n")
    fixture_git(foreign, "add", "staged.txt")
    (foreign / "untracked.txt").write_text("Keep this untracked file.\n")

    def foreign_snapshot():
        return {str(path.relative_to(foreign)): (path.read_bytes(), path.stat().st_mode & 0o7777)
                for path in foreign.rglob("*") if path.is_file()}

    before = foreign_snapshot()
    fixture_root = tmp_path / "isolated-source"
    fixture_root.mkdir()
    contaminated = {
        "GIT_DIR": str(foreign / ".git"), "GIT_WORK_TREE": str(foreign),
        "GIT_INDEX_FILE": str(foreign / ".git/index"),
        "GIT_COMMON_DIR": str(foreign / ".git"),
        "GIT_OBJECT_DIRECTORY": str(foreign / ".git/objects"),
        "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.worktree",
        "GIT_CONFIG_VALUE_0": str(foreign),
    }
    for key, value in contaminated.items():
        monkeypatch.setenv(key, value)
    # The unsafe inherited context really resolves to the foreign repository.
    unsafe_gitdir = subprocess.check_output([
        "git", "-C", str(fixture_root), "rev-parse", "--absolute-git-dir"])
    assert Path(unsafe_gitdir.decode().strip()) == foreign / ".git"
    lineage = source_lineage.__wrapped__(SimpleNamespace(mktemp=lambda name: fixture_root))
    assert Path(fixture_git(fixture_root, "rev-parse", "--absolute-git-dir").decode().strip()) == (
        fixture_root / ".git")
    bundle = restart_bundle.__wrapped__(tmp_path / "bundle", monkeypatch, lineage)
    assert not any(key.startswith("GIT_") for key in os.environ)
    assert runner._git(lineage.root, "rev-parse", "HEAD").decode().strip() == lineage.head
    assert admit(bundle)["stage"]["bond_index"] == 9
    assert foreign_snapshot() == before


def test_incomplete_original_parent_is_admitted_with_explicit_stationary_compatibility(restart_bundle):
    bundle = restart_bundle
    assert not (bundle.manifest_path.parent / "summary.json").exists()
    admitted = admit(bundle)
    assert bundle.parent_commit != bundle.current["head"]
    parent_model = runner._git(bundle.source_lineage.root, "show",
                              f"{bundle.parent_commit}:problems/paper_bubble.py")
    current_model = (bundle.source_lineage.root / "problems/paper_bubble.py").read_bytes()
    assert parent_model != current_model
    assert runner._physics_contract(parent_model) == runner._physics_contract(current_model)
    assert admitted["mesh_exchange"] == {bundle.packet["meshes"][0]["stored_path"]: str(bundle.mesh)}
    assert admitted["compatibility"]["parent_commit"] == bundle.parent_commit
    assert admitted["compatibility"]["physics_ast_sha256"]
    assert admitted["stage"]["bond_index"] == 9


@pytest.mark.parametrize("fault", ["state_bytes", "mesh_bytes", "mesh_missing", "parent_bytes",
    "parent_dirty", "unknown_source", "parent_source_hash", "case_bytes", "case_id",
    "case_sha", "azimuthal_packet", "azimuthal_parent", "core_bytes", "mesh_base",
    "mesh_reference", "stage_index", "stage_bond", "stage_ca", "wrong_bc_cache_marker",
    "completed_without_receipt"])
def test_restart_tampering_refuses_before_any_new_output(restart_bundle, tmp_path, fault):
    bundle = restart_bundle
    if fault == "state_bytes":
        bundle.state.write_bytes(bundle.state.read_bytes() + b"changed")
    elif fault == "mesh_bytes":
        bundle.mesh.write_bytes(b"changed")
    elif fault == "mesh_missing":
        bundle.mesh.unlink()
    elif fault == "parent_bytes":
        bundle.manifest_path.write_bytes(b"changed")
    elif fault == "parent_dirty":
        bundle.manifest["component"].update(clean=False, commit=bundle.parent_commit + "-dirty")
        rewrite_parent(bundle)
    elif fault == "unknown_source":
        bundle.manifest["component"].update(commit="0" * 40, head="0" * 40)
        bundle.manifest["component_commit"] = "0" * 40
        rewrite_parent(bundle)
    elif fault == "parent_source_hash":
        bundle.manifest["component"]["sources"]["problems/paper_mesh.py"]["sha256"] = "0" * 64
        rewrite_parent(bundle)
    elif fault == "case_bytes":
        bundle.case_path.write_bytes(bundle.case_path.read_bytes() + b" ")
    elif fault == "case_id":
        bundle.manifest["case_id"] = "other_case"
        rewrite_parent(bundle)
    elif fault == "case_sha":
        bundle.packet["case_sha256"] = "0" * 64
    elif fault == "azimuthal_packet":
        bundle.packet["azimuthal_stability"] = False
    elif fault == "azimuthal_parent":
        bundle.manifest["azimuthal_stability"] = False
        rewrite_parent(bundle)
    elif fault == "core_bytes":
        bundle.manifest["pyoomph"]["native_core"]["sha256"] = "0" * 64
        rewrite_parent(bundle)
    elif fault == "mesh_base":
        bundle.packet["mesh_reference_base"] = str(bundle.state.parent)
    elif fault == "mesh_reference":
        bundle.packet["meshes"][0]["stored_path"] = "wrong.msh"
    elif fault == "stage_index":
        bundle.packet["stage"]["bond_index"] = True
    elif fault == "stage_bond":
        bundle.packet["stage"]["bond"] = 0.9  # Exact original ladder value is required.
    elif fault == "stage_ca":
        bundle.packet["stage"]["ca_in"] = -0.02
    elif fault == "wrong_bc_cache_marker":
        bundle.packet["stage"]["bc_mode"] = "stationary"
    else:
        bundle.packet["stage"]["kind"] = "completed_polish"
    write_packet(bundle)
    out = tmp_path / "never-created/output"
    with pytest.raises(SystemExit) as error:
        runner.main([str(bundle.case_path), "--out", str(out), "--azimuthal-stability",
                     "--restart-from", str(bundle.packet_path)])
    assert error.value.code == 2 and not out.parent.exists()


def test_restart_check_is_read_only_and_manifest_binds_official_lineage(
    restart_bundle, tmp_path, monkeypatch,
):
    bundle = restart_bundle
    out = tmp_path / "new/output"
    arguments = [str(bundle.case_path), "--out", str(out), "--azimuthal-stability",
                 "--restart-from", str(bundle.packet_path)]
    assert runner.main([*arguments, "--check"]) == 0
    assert not out.parent.exists()

    def software_execute(case, directory, *, azimuthal_stability, restart):
        assert case == bundle.case and directory == out and azimuthal_stability is True
        manifest = json.loads((out / runner.MANIFEST).read_text())
        lineage = manifest["restart_from"]
        assert lineage["path"] == str(bundle.state)
        assert lineage["sha256"] == runner.sha256_file(bundle.state)
        assert lineage["parent_manifest"] == restart["parent_manifest"]
        assert lineage["packet_sha256"] == runner.sha256_file(bundle.packet_path)
        assert lineage["parent_component_commit"] == bundle.parent_commit
        assert lineage["parent_native_core_sha256"] == "3" * 64
        assert len((out / runner.PROGRESS).read_text().splitlines()) == 1
        return {"status": "completed", "completion_reached": True,
                "scientific_status": "software_fixture_only"}

    monkeypatch.setattr(runner, "run_model", software_execute)
    assert runner.main(arguments) == 0


def test_physics_or_polish_changes_are_incompatible_even_with_clean_metadata(restart_bundle):
    bundle = restart_bundle
    original = (ROOT / "problems/paper_bubble.py").read_bytes()
    changed = original.replace(b"self.target = target", b"self.target = target + 1")
    assert changed != original
    assert runner._physics_contract(original) != runner._physics_contract(changed)
    changed_polish = original.replace(b"min(40, case", b"min(80, case")
    assert runner._physics_contract(original) != runner._physics_contract(changed_polish)
    current = copy.deepcopy(bundle.current)
    current["sources"]["problems/paper_mesh.py"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="supporting method"):
        runner._parent_source_contract(bundle.manifest, current)


def test_old_damping_source_is_not_admitted_as_current_lineage(restart_bundle):
    bundle = restart_bundle
    old = bundle.source_lineage.old_commit
    assert old is not None, bundle.source_lineage.old_reason
    old_model = runner._git(bundle.source_lineage.root, "show", f"{old}:problems/paper_bubble.py")
    current_model = (bundle.source_lineage.root / "problems/paper_bubble.py").read_bytes()
    assert runner._physics_contract(old_model) != runner._physics_contract(current_model)
    parent = copy.deepcopy(bundle.manifest)
    parent["component_commit"] = old
    parent["component"].update(commit=old, head=old)
    for relative, record in parent["component"]["sources"].items():
        raw = runner._git(bundle.source_lineage.root, "show", f"{old}:{relative}")
        digest = hashlib.sha256(raw).hexdigest()
        record.update(sha256=digest, committed_sha256=digest)
    with pytest.raises(ValueError, match="equations, layout or bounded polish"):
        runner._parent_source_contract(parent, bundle.current)


@pytest.mark.parametrize("index", [-1, 17, True, 0.5])
def test_invalid_stationary_phase_index_refuses_without_native_import(index):
    case = paper_bubble.read_case(ROOT / "validation/herradaEtAl_paper_model/cases/h15-bo1p56.json")
    with pytest.raises(ValueError, match="stop index"):
        paper_bubble.stationary_stop_index(case, index)


@pytest.mark.parametrize("kind,start,stop", [
    ("pending_polish", 9, 8), ("completed_polish", 9, 8), ("completed_polish", 9, 9),
])
def test_stationary_phase_cannot_go_backwards_or_repeat_completed_polish(kind, start, stop):
    case = paper_bubble.read_case(ROOT / "validation/herradaEtAl_paper_model/cases/h15-bo1p56.json")
    with pytest.raises(ValueError, match="advance"):
        paper_bubble.stationary_stop_index(case, stop,
            restart={"stage": {"kind": kind, "bond_index": start}})


def test_phase_check_validates_before_provenance_or_output(tmp_path, monkeypatch):
    case = ROOT / "validation/herradaEtAl_paper_model/cases/h15-bo1p56.json"

    def no_provenance():
        raise AssertionError("--check must not inspect the native environment")

    monkeypatch.setattr(runner, "component_revision", no_provenance)
    monkeypatch.setattr(runner, "pyoomph_revision", no_provenance)
    assert runner.main([str(case), "--check", "--stop-after-bond-index", "0"]) == 0
    out = tmp_path / "absent"
    with pytest.raises(SystemExit) as error:
        runner.main([str(case), "--check", "--out", str(out),
                     "--stop-after-bond-index", "17"])
    assert error.value.code == 2 and not out.exists()


@pytest.mark.parametrize("failed", [None, "stationary", "lower_static_pressure", "flux",
                                   "volume", "volume_integrals"])
def test_phase_exit_requires_every_original_scientific_check(failed):
    checks = dict.fromkeys(("stationary", "lower_static_pressure", "flux", "volume",
                            "volume_integrals"), True)
    if failed is not None:
        checks[failed] = False
    passed = all(checks.values())
    summary = {"status": "phase_completed", "completion_reached": False,
               "phase_completion_reached": passed, "checks": checks,
               "scientific_status": "phase_checks_passed" if passed else "checks_failed"}
    assert runner.exit_status(summary) == (0 if passed else 1)
    assert summary["completion_reached"] is False


def test_phase_final_event_is_distinct_from_completed_case(restart_bundle, tmp_path, monkeypatch):
    bundle = restart_bundle
    out = tmp_path / "phase-output"

    def execute(case, output, *, azimuthal_stability, restart, stop_after_bond_index):
        assert stop_after_bond_index == 9 and restart["stage"]["kind"] == "pending_polish"
        assert json.loads((output / runner.MANIFEST).read_text())["stop_after_bond_index"] == 9
        return {"status": "phase_completed", "completion_reached": False,
                "phase_completion_reached": True, "scientific_status": "phase_checks_passed",
                "checks": {"stationary": True, "lower_static_pressure": True,
                           "flux": True, "volume": True, "volume_integrals": True}}

    monkeypatch.setattr(runner, "run_model", execute)
    assert runner.main([str(bundle.case_path), "--out", str(out), "--azimuthal-stability",
        "--restart-from", str(bundle.packet_path), "--stop-after-bond-index", "9"]) == 0
    events = [json.loads(line) for line in (out / runner.PROGRESS).read_text().splitlines()]
    assert events[-1]["status"] == "phase_completed"


def test_quality_remesh_damping_and_inversion_budgets_without_native_import():
    """Exercise the actual counter's event contract, not native hook dispatch/recovery."""
    function = ast.parse(inspect.getsource(paper_bubble.polish_confined_state)).body[0]
    budget = next(node for node in function.body if isinstance(node, ast.ClassDef))
    scope = {"GenericProblemHooks": object, "stage_limit": 40, "initial_relaxation": 0.5,
             "problem": SimpleNamespace(_get_inversion_reports=lambda: 0)}
    # Execute only the actual local counter class, excluding native imports.
    exec(  # noqa: S102
        compile(ast.Module(body=[budget], type_ignores=[]), "budget-software-fixture", "exec"),
        scope,
    )
    counter = scope["Budget"]()
    counter.actions_before_newton_solve()
    for _ in range(34):
        counter.actions_after_newton_step()
    counter.actions_after_newton_solve()
    counter.actions_before_remeshing([])
    counter.actions_after_remeshing()
    assert (counter.relaxation, counter.stage_updates, counter.updates) == (1.0, 0, 34)
    counter.actions_before_newton_solve()
    counter.actions_after_newton_step()
    counter.actions_before_remeshing([])
    counter.actions_after_remeshing()
    assert (counter.relaxation, counter.stage_updates, counter.updates) == (0.5, 1, 35)
    counter.actions_after_remeshing()  # Load notifications cannot reset or promote it.
    assert (counter.relaxation, counter.stage_updates, counter.updates) == (0.5, 1, 35)
    assert counter.remaining_updates() == 39
    counter.actions_before_remeshing([])
    counter.actions_after_remeshing()
    with pytest.raises(RuntimeError, match="three-remesh"):
        counter.actions_before_remeshing([])
    counter.updates = 160
    assert counter.remaining_updates() == 0
    with pytest.raises(RuntimeError, match="Newton budget"):
        counter.actions_before_newton_solve()


@pytest.mark.parametrize("bad", [b"", b"not a state", dump_header("fixture.msh")[:-1]])
def test_header_refuses_truncated_or_nonstate_files_without_native_import(tmp_path, bad):
    path = tmp_path / "bad.dump"
    path.write_bytes(bad)
    with pytest.raises(ValueError):
        runner.state_mesh_references(path)


@pytest.mark.parametrize("marker", ["init", "transient", "stationary"])
def test_serialized_bc_marker_is_literal_cache_metadata(tmp_path, marker):
    path = tmp_path / "cache.dump"
    path.write_bytes(dump_header("fixture.msh", marker=marker))
    assert runner.state_bc_cache_marker(path) == marker


def test_snapshot_fingerprint_normalizes_only_bound_mesh_identity_and_bc_label(tmp_path):
    first, second = tmp_path / "original.msh", tmp_path / "copied.msh"
    first.write_bytes(b"identical mesh bytes")
    second.write_bytes(first.read_bytes())
    a = dump_header(str(first), marker="init", payload=b"preserved native histories")
    b = dump_header(str(second), marker="stationary", payload=b"preserved native histories")
    sa = runner.snapshot_bc_cache_signature(a, mesh_reference_base=tmp_path)
    sb = runner.snapshot_bc_cache_signature(b, mesh_reference_base=tmp_path)
    assert sa["bc_cache_marker"] == "init" and sb["bc_cache_marker"] == "stationary"
    assert sa["sha256"] != sb["sha256"] and sa["payload_sha256"] == sb["payload_sha256"]
    changed_history = dump_header(str(second), marker="stationary", payload=b"changed native histories")
    assert runner.snapshot_bc_cache_signature(changed_history,
        mesh_reference_base=tmp_path)["payload_sha256"] != sa["payload_sha256"]
    second.write_bytes(b"different mesh bytes")
    assert runner.snapshot_bc_cache_signature(b,
        mesh_reference_base=tmp_path)["payload_sha256"] != sa["payload_sha256"]


def test_missing_bc_cache_or_nonzero_eigen_payload_is_refused(tmp_path):
    path = tmp_path / "bad-cache.dump"
    valid = dump_header("fixture.msh")
    no_cache = valid[:-len(runner._bc_cache_trailer("init"))] + struct.pack("<q", 11) + b"EOF_pyoomph"
    path.write_bytes(no_cache)
    with pytest.raises(ValueError, match="serialized BC cache"):
        runner.state_bc_cache_marker(path)
    path.write_bytes(valid[:-len(runner._bc_cache_trailer("init"))]
        + struct.pack("<qq", 1, 4) + b"init" + struct.pack("<qqq", 1, 0, 11) + b"EOF_pyoomph")
    with pytest.raises(ValueError, match="zero eigen/continuation"):
        runner.state_bc_cache_marker(path)


@pytest.mark.parametrize("stage_kind,index,stop", [
    ("pending_polish", 0, None), ("pending_polish", 9, None),
    ("completed_polish", 9, None), ("completed_polish", 16, None),
    ("fresh", 0, 0), ("fresh", 0, 4), ("fresh", 0, 16),
    ("pending_polish", 0, 0), ("pending_polish", 9, 9),
    ("pending_polish", 9, 12), ("completed_polish", 9, 12),
    ("completed_polish", 9, 16),
])
def test_resume_skips_seed_selects_bound_polish_and_finishes_unchanged_checks(
    tmp_path, monkeypatch, stage_kind, index, stop,
):
    """A Python orchestration stand-in; the real native smoke remains a separate run."""
    case = paper_bubble.read_case(ROOT / "validation/herradaEtAl_paper_model/cases/h15-bo1p56.json")
    schedule = paper_bubble.stationary_bond_schedule(case)
    calls = []
    parameters = {"Ca_in": SimpleNamespace(value=0.02), "Bo": SimpleNamespace(value=0.0)}
    geometry = paper_bubble.case_geometry(case)

    class SoftwareProblem:
        def __init__(self):
            self.geometry = geometry

        def set_output_directory(self, path):
            calls.append("output")

        def set_linear_solver(self, value):
            assert value == "superlu"

        def set_c_compiler(self, value):
            assert value == "system"

        def setup_for_stability_analysis(self, **kwargs):
            calls.append("azimuthal_setup")

        def initialise(self):
            calls.append("initialise")

        def run(self, *args, **kwargs):
            assert stage_kind == "fresh", "a resume must not regenerate its transient seed"
            calls.append("transient")

        def get_global_parameter(self, name):
            return parameters[name]

        def observable(self, name, domain="liquid"):
            if name in {"volume", "surface_volume"}:
                return geometry.volume if domain == "gas" or name == "surface_volume" else 1.0
            return 1.0 if name == "area" else 0.0

        def frame_speed(self):
            return 0.01

        def get_ode(self, domain):
            return SimpleNamespace(get_value=lambda *args, **kwargs: 0.0)

        def interface_polyline(self):
            return np.asarray([0.0, 1.0, 2.0]), np.asarray([0.0, 0.5, 0.0])

        def save_state(self, path, **kwargs):
            path = Path(path)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"software-only final-state fixture")

    @contextmanager
    def build(*args, **kwargs):
        assert kwargs["initial_bond"] == case["solve"]["initial_bond"]
        yield SoftwareProblem()

    def load(problem, same_case, output, restart, azimuthal_stability):
        assert same_case == case and azimuthal_stability is True
        calls.append("load_verified")
        parameters["Bo"].value = restart["stage"]["bond"]

    def polish(problem, same_case, output, label, *, initial_relaxation=0.5):
        assert same_case == case and same_case["solve"]["max_newton_iterations"] == 40
        calls.append(("polish", parameters["Bo"].value, initial_relaxation, label))
        return {"status": "software_fixture_only"}

    def checkpoint(problem, same_case, output, bond_index, azimuthal_stability):
        calls.append(("checkpoint", bond_index))
        return {"bond_index": bond_index,
                "resume_packet": f"checkpoints/bond_{bond_index:03d}/resume.json"}

    package = ModuleType("pyoomph")
    package.__path__ = []
    outputs = ModuleType("pyoomph.output")
    outputs.__path__ = []
    states = ModuleType("pyoomph.output.states")
    states.copy_state_file = lambda source, destination, **kwargs: Path(destination).write_bytes(
        Path(source).read_bytes())
    for name, module in (("pyoomph", package), ("pyoomph.output", outputs),
                         ("pyoomph.output.states", states)):
        monkeypatch.setitem(__import__("sys").modules, name, module)
    monkeypatch.setattr(paper_bubble, "build_problem", build)
    monkeypatch.setattr(paper_bubble, "_load_stationary_restart", load)
    monkeypatch.setattr(paper_bubble, "polish_confined_state", polish)
    monkeypatch.setattr(paper_bubble, "_checkpoint_stationary_state", checkpoint)
    monkeypatch.setattr(paper_bubble, "_stationary_residual", lambda problem: 0.0)
    runner.create_run_manifest(tmp_path, {"purpose": "stationary resume software fixture only"})
    restart = None if stage_kind == "fresh" else {
        "stage": {"kind": stage_kind, "bond_index": index, "bond": schedule[index]}}
    summary = paper_bubble.run_model(case, tmp_path, azimuthal_stability=True, restart=restart,
                                     stop_after_bond_index=stop)
    polishes = [event for event in calls if isinstance(event, tuple) and event[0] == "polish"]
    endpoint = len(schedule) - 1 if stop is None else stop
    first = index + 1 if stage_kind == "completed_polish" else index
    expected = schedule[first:endpoint + 1]
    assert [event[1] for event in calls if isinstance(event, tuple) and event[0] == "checkpoint"] == list(
        range(first, endpoint + 1))
    assert [event[1] for event in polishes] == expected
    assert [event[2] for event in polishes] == [0.5 if index == 0 and i == 0 else 1.0
                                             for i in range(len(expected))]
    assert calls[:4] == ["output", "azimuthal_setup", "initialise",
                         "transient" if stage_kind == "fresh" else "load_verified"]
    assert summary["bond"] == schedule[endpoint]
    assert summary["completion_reached"] is (endpoint == len(schedule) - 1)
    assert all(summary["checks"].values()) and summary["stationary_residual_linf"] == 0.0
    assert runner.exit_status(summary) == 0
    if endpoint < len(schedule) - 1:
        assert summary["checkpoint"] == "checkpoints/phase_final.dump"
        assert summary["status"] == "phase_completed"
        assert summary["scientific_status"] == "phase_checks_passed"
        assert summary["phase_completion_reached"] is True
        phase = summary["stationary_phase"]
        assert phase["stop_after_bond_index"] == endpoint
        assert phase["case_target_bond"] == 1.56 and phase["case_target_reached"] is False
        assert phase["verified_checkpoint"]["bond_index"] == endpoint
    else:
        assert summary["checkpoint"] == "checkpoints/final.dump"


def test_loaded_layout_refuses_missing_phase_phi_before_resumed_polish():
    problem = SimpleNamespace(is_normal_mode_stability_set_up=lambda: "azimuthal",
        _azimuthal_mode_param_m=SimpleNamespace(value=0), ndof=lambda: 2,
        get_dof_description=lambda: ([0, 1], ["liquid/velocity_phi", "gas/pressure"]))
    with pytest.raises(ValueError, match="azimuthal velocity layout"):
        paper_bubble.stationary_layout(problem, True)


@pytest.fixture
def state_problem(tmp_path):
    """Minimal full-state API stand-in with explicit save/load fault injection."""
    class StateProblem:
        def __init__(self):
            self.parameters = {"Ca_in": SimpleNamespace(value=0.02), "Bo": SimpleNamespace(value=0.0)}
            self.fields = np.asarray([1.0, 2.0])
            self.positional_mask = np.asarray([False, True], dtype=bool)
            self.pinned_values = np.asarray([7.0, 8.0, 0.0])
            self.eigen_data_in_states = False
            self._first_step = False
            self._taken_already_an_unsteady_step = True
            self._last_step_was_stationary = True
            self._last_bc_setting = "init"
            self._azimuthal_mode_param_m = SimpleNamespace(value=0)
            self.steady = False
            self.loads = []
            self.loaded_parameters = None
            self.corrupt_restore = False
            self.corrupt_pin_load = False
            self.corrupt_pin_restore = False
            self.corrupt_history_restore = False
            self.corrupt_history_load = False
            self.corrupt_bc_preparation = False
            self.update_bc_cache_marker = False
            self.bc_preparations = []
            self.history = [np.asarray([0.1, 0.2]), np.asarray([0.3, 0.4])]
            self.current_time = 8.0
            self.mesh = tmp_path / "default-native-standin.msh"
            self.mesh.write_bytes(b"native state software stand-in mesh")

        def get_global_parameter(self, name):
            return self.parameters[name]

        def get_current_dofs(self):
            return self.fields, self.positional_mask

        def get_current_pinned_values(self, with_positions):
            assert with_positions is True
            return self.pinned_values

        def interface_polyline(self):
            return np.asarray([0.0, 1.0]), np.asarray([0.0, 0.5])

        def observable(self, name, domain="liquid"):
            return 4.0

        def frame_speed(self):
            return 0.01

        def get_current_time(self, **kwargs):
            return self.current_time

        def actions_before_stationary_solve(self, *, force_reassign_eqs):
            assert force_reassign_eqs is False
            self.bc_preparations.append(force_reassign_eqs)
            if self.corrupt_bc_preparation:
                self.pinned_values[0] += 1
            if self.update_bc_cache_marker:
                self._last_bc_setting = "stationary"

        def is_normal_mode_stability_set_up(self):
            return "azimuthal"

        def ndof(self):
            return 2

        def get_dof_description(self):
            return [0, 1], ["liquid/velocity_phi", "gas/velocity_phi"]

        def ntime_stepper(self):
            return 1

        def time_stepper_pt(self, index):
            return SimpleNamespace(is_steady=lambda: self.steady,
                make_steady=lambda: setattr(self, "steady", True),
                undo_make_steady=lambda: setattr(self, "steady", False))

        def _snapshot_state(self):
            assert self.eigen_data_in_states is True
            record = {"fields": self.fields.tolist(),
                      "positional_mask": self.positional_mask.tolist(),
                      "pinned_values": self.pinned_values.tolist(),
                      "parameters": {k: v.value for k, v in self.parameters.items()},
                      "history": [value.tolist() for value in self.history], "time": self.current_time}
            return dump_header(str(self.mesh), marker=self._last_bc_setting,
                               payload=json.dumps(record, sort_keys=True).encode())

        def _restore_state(self, snapshot):
            import io

            self.load_state(io.BytesIO(snapshot))

        def load_state(self, source, **kwargs):
            import io

            self.loads.append((source, kwargs))
            memory = hasattr(source, "read")
            raw = source.read() if memory else Path(source).read_bytes()
            stream = io.BytesIO(raw)
            entries = runner._state_mesh_entries(stream)
            marker = runner.snapshot_bc_cache_signature(raw)["bc_cache_marker"]
            payload = raw[stream.tell():-len(runner._bc_cache_trailer(marker))]
            record = json.loads(payload) if payload.startswith(b"{") else None
            self._last_bc_setting = marker
            if record is not None:
                self.fields = np.asarray(record["fields"])
                self.positional_mask = np.asarray(record["positional_mask"], dtype=bool)
                self.pinned_values = np.asarray(record["pinned_values"])
                self.history = [np.asarray(value) for value in record["history"]]
                self.current_time = record["time"]
                for key, value in record["parameters"].items():
                    self.parameters[key].value = value
                if memory and self.corrupt_pin_restore:
                    self.pinned_values[0] += 1
            elif self.loaded_parameters:
                for key, value in self.loaded_parameters.items():
                    self.parameters[key].value = value
            if not memory:
                reference = entries[0][2]
                exchange = kwargs.get("additional_info", {}).get("exchange_msh_file", {})
                self.mesh = Path(exchange.get(reference, str(Path(source).parent / reference))).resolve()
            if not memory and self.corrupt_pin_load:
                self.pinned_values[0] += 1
            if (memory and self.corrupt_history_restore) or (not memory and self.corrupt_history_load):
                self.history[0][0] += 1
            if self.corrupt_restore:
                self.fields[0] += 1
            self._last_step_was_stationary = False

        def save_state(self, path, **kwargs):
            assert self.eigen_data_in_states is True
            Path(path).write_bytes(self._snapshot_state())

    return StateProblem


def test_native_load_gate_records_bound_meshes_az_forcing_and_snapshot_restore(
    restart_bundle, tmp_path, monkeypatch, state_problem,
):
    admitted = admit(restart_bundle)
    output = tmp_path / "new-native-standin"
    output.mkdir()
    runner.append_progress(output, {"event": "start"}, first=True)
    problem = state_problem()
    problem.loaded_parameters = {"Ca_in": 0.02, "Bo": admitted["stage"]["bond"]}
    monkeypatch.setattr(paper_bubble, "_stationary_residual", lambda problem: 1e-3)
    paper_bubble._load_stationary_restart(problem, restart_bundle.case, output, admitted, True)
    receipt = json.loads((output / "restart-load.json").read_text())
    assert receipt["verified"] is True and receipt["parameters"] == problem.loaded_parameters
    assert receipt["loaded_bc_cache_marker"] == "init"
    assert receipt["bc_mode"] == "init" and receipt["stationary_residual_linf"] == 1e-3
    assert receipt["bc_preparation"]["verified"] is True
    assert receipt["snapshot_restore"]["before"] == receipt["snapshot_restore"]["after"]
    array_receipt = receipt["snapshot_restore"]["before"]["arrays"]
    assert array_receipt["positional_dof_mask"]["dtype"] == "bool"
    assert array_receipt["pinned_values_with_positions"]["shape"] == [3]
    assert array_receipt["pinned_values_with_positions"]["sha256"] == hashlib.sha256(
        problem.pinned_values.tobytes()).hexdigest()
    assert receipt["snapshot_restore"]["verified"] is True
    assert receipt["layout"]["dof_names"] == ["liquid/velocity_phi", "gas/velocity_phi"]
    assert problem.loads[0][1]["additional_info"] == {"exchange_msh_file": admitted["mesh_exchange"]}
    assert len(problem.loads) == 2 and problem.eigen_data_in_states is False
    assert not problem.steady


@pytest.mark.parametrize("update_cache", [False, True])
def test_native_stationary_preparation_may_update_only_the_cache_label(state_problem, update_cache):
    problem = state_problem()
    problem.update_bc_cache_marker = update_cache
    proof = paper_bubble._prepare_stationary_bc_state(problem, True)
    assert proof["verified"] is True and problem.bc_preparations == [False]
    assert proof["before"]["bc_cache_marker"] == "init"
    assert proof["after"]["bc_cache_marker"] == ("stationary" if update_cache else "init")
    assert proof["before"]["arrays"] == proof["after"]["arrays"]
    assert proof["before"]["serialized_state"]["payload_sha256"] == proof["after"]["serialized_state"]["payload_sha256"]


@pytest.mark.parametrize("fault", ["forcing", "snapshot_restore", "pinned_restore", "history_restore",
                                 "bc_preparation", "changed_artifact"])
def test_native_load_gate_refuses_mismatch_before_verified_receipt(
    restart_bundle, tmp_path, monkeypatch, state_problem, fault,
):
    admitted = admit(restart_bundle)
    output = tmp_path / "native-refusal"
    output.mkdir()
    runner.append_progress(output, {"event": "start"}, first=True)
    problem = state_problem()
    original_fields = problem.fields.copy()
    original_mask = problem.positional_mask.copy()
    original_profile = [value.copy() for value in problem.interface_polyline()]
    problem.loaded_parameters = {"Ca_in": 0.02, "Bo": admitted["stage"]["bond"]}
    monkeypatch.setattr(paper_bubble, "_stationary_residual", lambda problem: 1e-3)
    if fault == "forcing":
        problem.loaded_parameters["Bo"] = 0.0
    elif fault == "snapshot_restore":
        problem.corrupt_restore = True
    elif fault == "pinned_restore":
        problem.corrupt_pin_restore = True
    elif fault == "history_restore":
        problem.corrupt_history_restore = True
    elif fault == "bc_preparation":
        problem.corrupt_bc_preparation = True
    else:
        restart_bundle.mesh.write_bytes(b"altered after admission")
    with pytest.raises(ValueError):
        paper_bubble._load_stationary_restart(problem, restart_bundle.case, output, admitted, True)
    assert not (output / "restart-load.json").exists()
    assert len((output / runner.PROGRESS).read_text().splitlines()) == 1
    assert problem.eigen_data_in_states is False
    if fault == "changed_artifact":
        assert problem.loads == []
    if fault == "pinned_restore":
        assert np.array_equal(problem.fields, original_fields)
        assert np.array_equal(problem.positional_mask, original_mask)
        assert all(np.array_equal(a, b) for a, b in zip(
            problem.interface_polyline(), original_profile, strict=True))
        assert problem.pinned_values[0] == 8.0


@pytest.mark.parametrize("marker,corruption", [("init", None), ("transient", None),
    ("stationary", None), ("init", "free_dofs"), ("init", "pinned_values"), ("init", "history")])
def test_post_polish_checkpoint_is_exclusive_relocated_and_verified_before_progress(
    tmp_path, monkeypatch, state_problem, marker, corruption,
):
    import sys

    case = paper_bubble.read_case(ROOT / "validation/herradaEtAl_paper_model/cases/h15-bo1p56.json")
    problem = state_problem()
    problem._last_bc_setting = marker
    problem.corrupt_restore = corruption == "free_dofs"
    problem.corrupt_pin_load = corruption == "pinned_values"
    problem.corrupt_history_load = corruption == "history"
    original_fields = problem.fields.copy()
    original_mask = problem.positional_mask.copy()
    original_profile = [value.copy() for value in problem.interface_polyline()]
    (tmp_path / "solver").mkdir()
    problem.mesh = tmp_path / "solver/original.msh"
    problem.mesh.write_bytes(b"Gmsh checkpoint software fixture")
    manifest = {"case_sha256": "3" * 64, "purpose": "checkpoint software fixture"}
    runner.create_run_manifest(tmp_path, manifest)
    runner.append_progress(tmp_path, {"event": "start"}, first=True)
    package = ModuleType("pyoomph")
    package.__path__ = []
    outputs = ModuleType("pyoomph.output")
    outputs.__path__ = []
    states = ModuleType("pyoomph.output.states")

    def copy_state(source, destination, **kwargs):
        destination = Path(destination)
        (destination.parent / "original.msh").write_bytes(problem.mesh.read_bytes())
        source_data = Path(source).read_bytes()
        reference = str(problem.mesh).encode()
        old = struct.pack("<q", len(reference)) + reference
        new = struct.pack("<q", len(b"original.msh")) + b"original.msh"
        destination.write_bytes(source_data.replace(old, new, 1))

    states.copy_state_file = copy_state
    for name, module in (("pyoomph", package), ("pyoomph.output", outputs),
                         ("pyoomph.output.states", states)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(paper_bubble, "_stationary_residual", lambda problem: 1e-12)
    if corruption is not None:
        with pytest.raises(ValueError, match="same-state round trip|history on load"):
            paper_bubble._checkpoint_stationary_state(problem, case, tmp_path, 0, True)
        assert not (tmp_path / "checkpoints/bond_000/resume.json").exists()
        assert len((tmp_path / runner.PROGRESS).read_text().splitlines()) == 1
        if corruption == "pinned_values":
            assert np.array_equal(problem.fields, original_fields)
            assert np.array_equal(problem.positional_mask, original_mask)
            assert all(np.array_equal(a, b) for a, b in zip(
                problem.interface_polyline(), original_profile, strict=True))
            assert problem.pinned_values[0] == 8.0
    else:
        result = paper_bubble._checkpoint_stationary_state(problem, case, tmp_path, 0, True)
        packet_path = tmp_path / result["resume_packet"]
        packet = json.loads(packet_path.read_text())
        assert packet["roundtrip"]["verified"] is True
        assert packet["stage"]["kind"] == "completed_polish" and packet["stage"]["bond_index"] == 0
        assert packet["stage"]["bc_mode"] == marker
        assert packet["roundtrip"]["bc_preparation"]["verified"] is True
        assert packet["meshes"][0]["sha256"] == runner.sha256_file(problem.mesh)
        assert Path(packet["meshes"][0]["path"]).parent == packet_path.parent
        before = packet_path.read_bytes()
        with pytest.raises(FileExistsError):
            paper_bubble._checkpoint_stationary_state(problem, case, tmp_path, 0, True)
        assert packet_path.read_bytes() == before
        events = [json.loads(line) for line in (tmp_path / runner.PROGRESS).read_text().splitlines()]
        assert [event["event"] for event in events] == ["start", "stationary_checkpoint"]
    assert problem.eigen_data_in_states is False and not problem.steady
    assert problem._last_step_was_stationary is True
