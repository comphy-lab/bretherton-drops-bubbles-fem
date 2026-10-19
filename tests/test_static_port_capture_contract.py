"""Manufactured producer envelopes; native imports are denied by the launcher."""

import copy
import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from runners import check_static_port_capture as contract

NONCLAIMS = [
    "Original-process Python lifecycle equivalence is unestablished; documented load normalization is separate.",
    "Parent-versus-loaded full serialized history/process equivalence is unestablished; run-statement metadata may normalize on load.",
    "No qualified restart packet, dynamic/fold certificate or original-full-state equivalence is emitted.",
]


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = value if isinstance(value, bytes) else (json.dumps(value, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}


def record(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def rig(tmp_path):
    component = tmp_path / "component"
    put(component / ".git/HEAD", ("1" * 40 + "\n").encode())
    exporter = put(component / "runners/extract_paper_port.py", b"manufactured exporter bytes, never executed")
    method = put(component / "problems/paper_mesh.py", b"manufactured method bytes, never imported")
    case = {"schema": "pyoomph-case-v1", "case_id": "software-contract-only",
            "physics": {"problem": "finite_gas_bubble", "ca_in": .02},
            "mesh": {"template": "PaperCornerRefinedMesh"},
            "tolerances": {"newton": 1e-8, "pressure_boundary_absolute": 1e-6,
                           "flux_absolute": 1e-8, "volume_relative": 1e-6}}
    case_record = put(component / "validation/case.json", case)
    array = lambda label: {"shape": [2], "dtype": "float64", "sha256": hashlib.sha256(label.encode()).hexdigest()}
    parent = {"arrays": {name: array(name) for name in ("free_dofs", "positional_dof_mask",
                    "pinned_values_with_positions", "interface_r", "interface_z")},
              "serialized_state": {"bc_cache_marker": "init", "sha256": "a" * 64, "payload_sha256": "b" * 64},
              "parameters": {"Ca_in": .02, "Bo": .5}, "volume": 4.2, "frame_speed": .2,
              "time": .4, "bc_cache_marker": "init", "layout": {"ndof": 2, "mode_setup": False,
                  "dof_names": ["liquid/pressure"], "dof_layout_sha256": "c" * 64, "base_mode": None}}
    manifest = put(tmp_path / "parent/run-manifest.json", {"software": "manifest"})
    state = {**put(tmp_path / "parent/state.dump", b"synthetic state bytes; not native"), "format": "portable_file"}
    mesh = {**put(tmp_path / "parent/mesh.msh", b"synthetic mesh bytes; not native"), "stored_path": "mesh.msh"}
    packet = {"schema": "herrada-paper-stationary-resume-v1", "parent_manifest": manifest,
        "case_sha256": case_record["sha256"], "state": state, "meshes": [mesh],
        "stage": {"kind": "completed_polish", "bond_index": 5, "bond": .5, "ca_in": .02, "bc_mode": "init"},
        "roundtrip": {"verified": True, "after": parent}}
    packet_record = put(tmp_path / "parent/resume.json", packet)
    scalars = {"stationary_residual_linf": 1e-12, "lower_pressure_rms": 0., "lower_flux": .1,
               "upper_flux": .1, "gas_volume": 4.2, "surface_volume": 4.2, "frame_speed": .2}
    summary = put(tmp_path / "parent/summary.json", {"status": "phase_completed", **scalars})
    native_core = put(tmp_path / "environment/native.so", b"synthetic core bytes; never loaded")
    interpreter_target = tmp_path / "environment/base-python"
    put(interpreter_target, b"synthetic interpreter bytes; never executed")
    prefix = tmp_path / "environment/venv"
    config = put(prefix / "pyvenv.cfg", b"synthetic venv configuration")
    interpreter = prefix / "bin/python"
    interpreter.parent.mkdir()
    interpreter.symlink_to(interpreter_target)
    revision = {"head": "1" * 40, "commit": "1" * 40, "clean": True, "status": [],
                "declared_commit": None, "sources": {"problems/paper_mesh.py": {
                    "sha256": method["sha256"], "committed_sha256": method["sha256"], "committed_matches": True}}}
    environment = {"available": True, "version": "software", "commit": "2" * 40,
        "url": "https://example.invalid/synthetic", "native_core": native_core,
        "direct_url": {"url": "https://example.invalid/synthetic", "vcs_info": {"vcs": "git", "commit_id": "2" * 40}},
        "interpreter": {"executable": str(interpreter), "resolved_executable": str(interpreter_target),
                        "prefix": str(prefix), "base_prefix": str(prefix.parent), "version": "synthetic"}}
    declaration = {"schema": "herrada-qualified-port-admission-v1", "case": case, "case_record": case_record,
        "packet": packet_record, "summary": summary, "restart": {**packet, "packet": packet_record},
        "producer_scalars": scalars, "producer_scalar_provenance": {name: {"record": summary, "field": name} for name in scalars},
        "exporter": {**exporter, "commit": revision["commit"]}, "component": revision,
        "environment": environment, "native_execution_ready": False, "blockers": ["native unadmitted"], "nonclaims": NONCLAIMS}
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    output = attempt / "capture-output"
    deadline = {"schema": "herrada-static-port-deadline-v1", "not_after_utc":
        (datetime.now(UTC) + timedelta(minutes=2)).isoformat(), "output": str(output),
        **{name: declaration[name] for name in ("exporter", "component", "environment", "packet", "summary")},
        "case": case_record}
    deadline_record = put(tmp_path / "deadline.json", deadline)
    reservation = {"schema": "research-compute-reservation-v1", "project": "software-only", "simulation": "fixture",
                   "reservation_id": "software-only/fixture", "generation_id": "fixture-generation", "cpus": [0], "status": "held"}
    identity = {name: reservation[name] for name in ("project", "simulation", "reservation_id", "generation_id", "cpus")}
    identity.update(uid=os.getuid(), unit="synthetic-not-started.service", attempt_directory=str(attempt), output=str(output),
        capture_argv=[str(interpreter), exporter["path"], case_record["path"], "--out", str(output),
            "--parent", packet_record["path"], "--parent-sha256", packet_record["sha256"],
            "--summary", summary["path"], "--summary-sha256", summary["sha256"],
            "--deadline", deadline_record["path"], "--deadline-sha256", deadline_record["sha256"]])
    root = {"schema": "herrada-static-port-root-evidence-v1", "component": revision,
        "checker": record(Path(contract.__file__).resolve()),
        "interpreter": {"path": str(interpreter), "resolved_path": str(interpreter_target),
                        "sha256": record(interpreter_target)["sha256"], "venv_config": config},
        "reservation": reservation, "run_identity": identity}
    metadata = put(tmp_path / "metadata.json", {"status": "metadata_checked", "admission": declaration})
    root_record = put(tmp_path / "root-evidence.json", root)
    return SimpleNamespace(root_dir=tmp_path, declaration=declaration, metadata=metadata, root=root,
        root_record=root_record, deadline=deadline, deadline_record=deadline_record, output=output,
        case=case, parent=parent, scalars=scalars, state=state, mesh=mesh, method=method, core=native_core)


def entry(rig):
    return contract.check_entry(rig.metadata, rig.deadline_record, rig.root_record)


def refresh_metadata(rig):
    rig.metadata = put(Path(rig.metadata["path"]), {"status": "metadata_checked", "admission": rig.declaration})


def produce(rig):
    checked = entry(rig)
    assert checked["metadata_pass"], checked
    report_path = rig.root_dir / "entry-report.json"
    contract.write_report(report_path, checked)
    entry_record = record(report_path)
    owned_state = put(rig.output / "owned-inputs/state.dump", Path(rig.state["path"]).read_bytes())
    owned_mesh = put(rig.output / "owned-inputs/mesh-0001.msh", Path(rig.mesh["path"]).read_bytes())
    baseline = {"arrays": {name: copy.deepcopy(rig.parent["arrays"][name]) for name in
                           ("free_dofs", "positional_dof_mask", "pinned_values_with_positions")},
        **{name: copy.deepcopy(rig.parent[name]) for name in ("layout", "parameters", "bc_cache_marker", "time")},
        "case": rig.case, "template": {"type": "PaperCornerRefinedMesh", "corner_refinement_active": True,
                                      "declared_corner_refinement_active": True},
        "python_flags": {"_first_step": False, "_last_step_was_stationary": False},
        "serialized_state": {"sha256": "d" * 64, "payload_sha256": "e" * 64, "bc_cache_marker": "init"},
        "steppers": [{"identity": 41, "steady": True, "dts": [.1, .1]}], "unsteady_steps": 3,
        "registries": {"_interfacemeshes": {"members": [11, 12]}}}
    measured = {**rig.scalars, "lower_port_area": 1., "lower_pressure_squared_integral": 0.,
        "checks": {name: True for name in ("stationary", "lower_static_pressure", "flux", "volume", "volume_integrals")}}
    capture = {"schema": "herrada-native-port-slots-candidate-v1", "native_state_preservation_certified": False,
        "coordinates_solver_r_z": [[0., 0.], [.7, 0.]], "raw_physical_payload": {"retain": [1, 2, 3]},
        "native_producer_integrals_before": measured, "native_producer_integrals_after": copy.deepcopy(measured),
        "static_parent_correspondence": {"static_current_arrays_layout_forcing_bc_time_case_q4": "verified",
            "parent_loaded_payload_equal": False,
            "payload_comparison_role": "diagnostic only; no parent full-history/process equivalence gate",
            "parent_full_history_process_equivalence": "UNESTABLISHED NONCLAIM"},
        "loaded_state_preservation": {"verified": True, "restored": True, "baseline": baseline,
            "snapshot_sha256": "d" * 64, "temporary_identity_anchors_released": True, "registry_container_changes": [],
            "original_process_lifecycle_equivalence": "UNESTABLISHED NONCLAIM", "observed_load_flags": baseline["python_flags"]}}
    envelope = {"schema": "herrada-static-port-capture-v1", "status": "static_capture_verified",
        "admission": rig.declaration, "deadline": rig.deadline_record,
        "owned_inputs": {"state": owned_state, "meshes": [owned_mesh], "mesh_exchange": {"mesh.msh": owned_mesh["path"]}},
        "zero_operation_attempts": [], "problem_context_exit_verified": True,
        "cleanup": "owned evidence retained", "nonclaims": NONCLAIMS, "capture": capture}
    path = rig.output / "capture.json"
    put(path, envelope)
    return entry_record, path, envelope


def test_entry_is_metadata_only_and_leaves_output_absent(rig):
    checked = entry(rig)
    assert checked["metadata_pass"] and not rig.output.exists()
    assert checked["claims"]["native_admitted"] is False
    assert checked["claims"]["root_evidence_authenticated"] is False
    assert checked["claims"]["live_resource_process_attestation"] is False


def test_result_retains_full_producer_envelope_without_interpreting_fields(rig):
    entry_record, path, envelope = produce(rig)
    before = path.read_bytes()
    checked = contract.check_result(entry_record, 0)
    assert checked["metadata_pass"], checked
    assert checked["raw_envelope"]["sha256"] == hashlib.sha256(before).hexdigest()
    assert path.read_bytes() == before and json.loads(before) == envelope
    assert checked["claims"]["physics_or_continuum_certificate"] is False
    assert checked["claims"]["native_import_or_load_verified"] is False


@pytest.mark.parametrize("fault", ["path", "digest"])
def test_packet_record_equality_is_required_independently(rig, fault):
    rig.declaration["restart"]["packet"] = copy.deepcopy(rig.declaration["packet"])
    rig.declaration["restart"]["packet"][fault if fault == "path" else "sha256"] = "/different/resume.json" if fault == "path" else "0" * 64
    refresh_metadata(rig)
    checked = entry(rig)
    assert not checked["metadata_pass"] and "packet path/digest" in checked["first_failure"]


@pytest.mark.parametrize("which", ["method", "core", "case_record", "packet", "summary"])
def test_changed_immutable_bytes_refuse_entry(rig, which):
    binding = getattr(rig, which) if which in {"method", "core"} else rig.declaration[which]
    Path(binding["path"]).write_bytes(b"altered")
    checked = entry(rig)
    assert not checked["metadata_pass"] and "hash changed" in checked["first_failure"]


@pytest.mark.parametrize("fault", ["binding", "expired"])
def test_deadline_binding_and_expiry_refuse(rig, fault):
    if fault == "binding": rig.deadline["output"] = str(rig.root_dir / "different")
    else: rig.deadline["not_after_utc"] = (datetime.now(UTC) - timedelta(seconds=1)).isoformat()
    rig.deadline_record = put(Path(rig.deadline_record["path"]), rig.deadline)
    checked = entry(rig)
    assert not checked["metadata_pass"] and "deadline" in checked["first_failure"]


def test_output_collision_and_separate_report_ownership(rig):
    rig.output.mkdir()
    foreign = rig.output / "keep.txt"
    foreign.write_text("retain")
    checked = entry(rig)
    assert not checked["metadata_pass"] and foreign.read_text() == "retain"
    with pytest.raises(ValueError, match="separate"):
        contract.write_report(rig.output / "checker.json", checked)


@pytest.mark.parametrize("fault", ["nonzero", "missing", "ambiguous", "foreign", "unowned"])
def test_actual_result_availability_and_ownership_control_qualification(rig, monkeypatch, fault):
    entry_record, path, _ = produce(rig)
    if fault == "missing": path.unlink()
    if fault == "ambiguous": put(rig.output / "failure.json", {"schema": "herrada-static-port-failure-v1"})
    if fault == "foreign": put(path, {"schema": "unrelated"})
    if fault == "unowned":
        original = contract._facts
        def facts(file):
            value = original(file)
            if file == path: value["uid"] += 1
            return value
        monkeypatch.setattr(contract, "_facts", facts)
    checked = contract.check_result(entry_record, 7 if fault == "nonzero" else 0)
    assert not checked["metadata_pass"] and checked["restoration"] == "UNESTABLISHED"
    assert "artifacts" in checked
    if fault == "ambiguous": assert set(checked["raw_envelopes"]) == {"capture.json", "failure.json"}
    if fault == "nonzero": assert checked["first_failure"] == "observed capture exit is nonzero or unavailable"


@pytest.mark.parametrize("fault", ["field", "admission", "deadline", "audit", "context", "nonclaim", "owned", "scalar", "loaded", "flags"])
def test_success_claims_do_not_override_bound_preservation_predicates(rig, fault):
    entry_record, path, envelope = produce(rig)
    if fault == "field": envelope["capture"]["loaded_state_preservation"]["baseline"]["arrays"]["free_dofs"]["sha256"] = "0" * 64
    elif fault == "admission": envelope["admission"] = {"foreign": True}
    elif fault == "deadline": envelope["deadline"]["sha256"] = "0" * 64
    elif fault == "audit": envelope["zero_operation_attempts"] = ["solve"]
    elif fault == "context": envelope["problem_context_exit_verified"] = False
    elif fault == "nonclaim": envelope["capture"]["static_parent_correspondence"]["parent_full_history_process_equivalence"] = "verified"
    elif fault == "owned": Path(envelope["owned_inputs"]["state"]["path"]).write_bytes(b"altered owned state")
    elif fault == "scalar": envelope["capture"]["native_producer_integrals_before"]["lower_pressure_rms"] = 1.
    elif fault == "loaded": envelope["capture"]["loaded_state_preservation"]["restored"] = False
    else: envelope["capture"]["loaded_state_preservation"]["observed_load_flags"] = {"changed": True}
    put(path, envelope)
    checked = contract.check_result(entry_record, 0)
    assert not checked["metadata_pass"]
    expected = {"field": "changed static array", "admission": "capture admission differs",
        "deadline": "capture deadline record differs", "audit": "operation/context-exit", "context": "operation/context-exit",
        "nonclaim": "static correspondence or full-history", "owned": "immutable input hash changed",
        "scalar": "producer scalar reproduction", "loaded": "loaded-state preservation", "flags": "loaded flags/snapshot"}
    assert expected[fault] in checked["first_failure"]


def test_failure_preserves_first_error_and_actual_raw_availability(rig):
    entry_record, path, _ = produce(rig)
    path.unlink()
    failure = {"schema": "herrada-static-port-failure-v1", "status": "failed", "primary_error": "first producer error",
        "cleanup_errors": ["secondary cleanup error"], "restoration": {"verified": True, "status": "claimed"},
        "scalar_observations": [{"stage": "before_export", "values": {"lower_pressure_rms": 1.}}]}
    failure_path = rig.output / "failure.json"
    put(failure_path, failure)
    checked = contract.check_result(entry_record, 1)
    assert checked["first_failure"] == "observed capture exit is nonzero or unavailable"
    assert checked["producer_failure"] == failure
    assert checked["raw_envelope"]["path"] == str(failure_path)
    assert checked["restoration"] == "UNESTABLISHED"


def test_changed_post_input_is_unqualified(rig):
    entry_record, _, _ = produce(rig)
    Path(rig.declaration["summary"]["path"]).write_bytes(b"changed after entry")
    checked = contract.check_result(entry_record, 0)
    assert not checked["metadata_pass"] and "hash changed" in checked["first_failure"]
    assert checked["artifacts"]["capture.json"]["present"] is True


def test_current_head_change_refuses_without_git_or_children(rig):
    component = Path(rig.declaration["exporter"]["path"]).parents[1]
    (component / ".git/HEAD").write_text("0" * 40 + "\n")
    checked = entry(rig)
    assert not checked["metadata_pass"] and "current source HEAD differs" in checked["first_failure"]


def test_result_deadline_is_checked_after_the_final_envelope_hash(rig, monkeypatch):
    entry_record, path, _ = produce(rig)
    original = contract._read
    observed = []
    clock = [datetime.now(UTC)]
    class Clock:
        fromisoformat = staticmethod(datetime.fromisoformat)
        @staticmethod
        def now(zone): return clock[0]
    def read(file, **kwargs):
        result = original(file, **kwargs)
        if file == path:
            observed.append(True)
            if len(observed) == 2:
                clock[0] = datetime.fromisoformat(rig.deadline["not_after_utc"]) + timedelta(seconds=1)
        return result
    monkeypatch.setattr(contract, "datetime", Clock)
    monkeypatch.setattr(contract, "_read", read)
    checked = contract.check_result(entry_record, 0)
    assert not checked["metadata_pass"] and "deadline expired" in checked["first_failure"]


def test_metadata_report_cannot_dirty_the_source_checkout(rig):
    path = Path(contract.__file__).resolve().parents[1] / "uncreated-contract-report.json"
    with pytest.raises(ValueError, match="outside source"):
        contract.write_report(path, entry(rig))
    assert not path.exists()


@pytest.mark.parametrize("cpus", [[], [0, 0]])
def test_normalised_root_claim_shape_is_checked_without_attesting_capacity(rig, cpus):
    rig.root["reservation"]["cpus"] = cpus
    rig.root["run_identity"]["cpus"] = cpus
    rig.root_record = put(Path(rig.root_record["path"]), rig.root)
    checked = entry(rig)
    assert not checked["metadata_pass"] and "CPU claim is invalid" in checked["first_failure"]
    assert checked["claims"]["live_resource_process_attestation"] is False


def test_report_path_is_fresh_and_cli_never_creates_exporter_output(rig, capsys):
    report_path = rig.root_dir / "entry-cli.json"
    args = ["entry", "--metadata", rig.metadata["path"], "--metadata-sha256", rig.metadata["sha256"],
        "--deadline", rig.deadline_record["path"], "--deadline-sha256", rig.deadline_record["sha256"],
        "--root-evidence", rig.root_record["path"], "--root-evidence-sha256", rig.root_record["sha256"],
        "--report", str(report_path)]
    assert contract.main(args) == 0 and not rig.output.exists()
    before = report_path.read_bytes()
    assert contract.main(args) == 2 and report_path.read_bytes() == before
    assert "unavailable" in capsys.readouterr().err


@pytest.mark.parametrize('role,value', [('root', None), ('root', {'reservation': None}), ('deadline', []), ('metadata', []), ('root', {'run_identity': []})])
def test_malformed_objects_are_written_refusals(rig, role, value):
    target = {'root': rig.root_record, 'deadline': rig.deadline_record, 'metadata': rig.metadata}[role]
    if role == 'root' and isinstance(value, dict):
        document = copy.deepcopy(rig.root)
        document.update(value)
        value = document
    changed = put(Path(target['path']), value)
    if role == 'root': rig.root_record = changed
    elif role == 'deadline': rig.deadline_record = changed
    else: rig.metadata = changed
    checked = entry(rig)
    assert not checked['metadata_pass']
    path = rig.root_dir / 'malformed-refusal.json'
    contract.write_report(path, checked)
    assert json.loads(path.read_text())['first_failure'] == checked['first_failure']


@pytest.mark.parametrize('raw', [b'[]', b'null', b'{"x":NaN}', b'{"x":Infinity}', b'{"x":1e999}', b'{"x":'+b'9'*400+b'}'])
def test_malformed_envelope_retains_hash_and_written_refusal(rig, raw):
    entry_record, path, _ = produce(rig)
    path.write_bytes(raw)
    checked = contract.check_result(entry_record, 0)
    assert not checked['metadata_pass']
    assert checked['raw_envelope']['sha256'] == hashlib.sha256(raw).hexdigest()
    report = rig.root_dir / 'bad-envelope.json'
    contract.write_report(report, checked)
    assert 'JSON' in json.loads(report.read_text())['first_failure']


@pytest.mark.parametrize('fault', ['bad-root-digest', 'missing-root', 'bad-entry-digest'])
def test_cli_binding_failure_persists_without_rebinding_failed_input(rig, fault):
    report = rig.root_dir / 'cli-refusal.json'
    if fault == 'bad-entry-digest':
        entry_record, _, _ = produce(rig)
        args = ['result', '--entry', entry_record['path'], '--entry-sha256', '0'*64, '--exit-code', '0']
    else:
        if fault == 'missing-root': Path(rig.root_record['path']).unlink()
        args = ['entry', '--metadata', rig.metadata['path'], '--metadata-sha256', rig.metadata['sha256'],
                '--deadline', rig.deadline_record['path'], '--deadline-sha256', rig.deadline_record['sha256'],
                '--root-evidence', rig.root_record['path'], '--root-evidence-sha256', '0'*64]
    assert contract.main([*args, '--report', str(report)]) == 1
    result = json.loads(report.read_text())
    assert not result['metadata_pass'] and result['report_boundary_hints']['verified_for_admission'] is False
    assert 'hash changed' in result['first_failure'] or 'unavailable' in result['first_failure']


def test_missing_entry_has_explicit_unknown_report_boundary(rig):
    checked = contract.check_result({'path': str(rig.root_dir/'missing-entry.json'), 'sha256': '0'*64}, 1)
    assert checked['report_boundary_hints']['unknown'] is True
    with pytest.raises(ValueError, match='boundary unknown'):
        contract.write_report(rig.root_dir/'unsafe-unknown.json', checked)


@pytest.mark.parametrize('failure', [False, True])
def test_expired_envelope_is_retained_but_never_qualified(rig, monkeypatch, failure):
    entry_record, path, _ = produce(rig)
    if failure:
        path.unlink()
        path = rig.output/'failure.json'
        put(path, {'schema':'herrada-static-port-failure-v1', 'status':'failed', 'primary_error':'deadline expired'})
    class Clock:
        fromisoformat = staticmethod(datetime.fromisoformat)
        @staticmethod
        def now(zone): return datetime.fromisoformat(rig.deadline['not_after_utc'])+timedelta(seconds=1)
    monkeypatch.setattr(contract, 'datetime', Clock)
    checked = contract.check_result(entry_record, 1 if failure else 0)
    assert not checked['metadata_pass'] and checked['raw_envelope']['sha256'] == record(path)['sha256']
    assert checked['restoration'] == 'UNESTABLISHED'
    if failure: assert checked['producer_failure']['primary_error'] == 'deadline expired'
    else: assert 'deadline expired' in checked['first_failure']


@pytest.mark.parametrize('kind', ['loose', 'packed', 'unresolved'])
def test_symbolic_head_paths_are_exercised(rig, kind):
    git = Path(rig.declaration['exporter']['path']).parents[1]/'.git'
    (git/'HEAD').write_text('ref: refs/heads/nested/test\n')
    if kind == 'loose': put(git/'refs/heads/nested/test', ('1'*40+'\n').encode())
    if kind == 'packed': put(git/'packed-refs', ('# pack-refs\n'+'1'*40+' refs/heads/nested/test\n').encode())
    checked = entry(rig)
    assert checked['metadata_pass'] is (kind != 'unresolved')
    if kind == 'unresolved': assert 'unavailable' in checked['first_failure']


def test_cli_result_success_and_refusal_reports(rig):
    entry_record, path, _ = produce(rig)
    args = ['result', '--entry', entry_record['path'], '--entry-sha256', entry_record['sha256'], '--exit-code', '0']
    assert contract.main([*args, '--report', str(rig.root_dir/'result-cli.json')]) == 0
    before = (rig.root_dir/'result-cli.json').read_bytes()
    assert contract.main([*args, '--report', str(rig.root_dir/'result-cli.json')]) == 2
    assert (rig.root_dir/'result-cli.json').read_bytes() == before
    put(path, [])
    assert contract.main([*args, '--report', str(rig.root_dir/'result-cli-refusal.json')]) == 1
    assert 'JSON object required' in json.loads((rig.root_dir/'result-cli-refusal.json').read_text())['first_failure']
