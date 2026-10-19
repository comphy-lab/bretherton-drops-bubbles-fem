"""Synthetic contracts only; the external launcher denies native imports first."""

import ast
import copy
import json
import os
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from problems import paper_bubble as model
from runners import extract_paper_port as export


def synthetic_case():
    return {"schema": "pyoomph-case-v1", "benchmark_schema": "herrada-paper-model-v2",
        "case_id": "software-port-only", "geometry": {"kind": "axisymmetric", "coordinates": ["r", "z"], "frame": "co-moving"},
        "nondimensionalization": {"surface_tension": 1., "liquid_viscosity": 1., "volume_equivalent_radius": 1.},
        "physics": {"problem": "finite_gas_bubble", "reynolds": 0., "bond": 1.56, "ca_in": .02,
            "r0": 1., "r_tube": .7, "vhat": (1/.7)**3, "domain_over_r": 15., "upper_tip_over_r": 10.,
            "gas_density_ratio": .000949, "gas_viscosity_ratio": .000018, "seed_radius_over_tube": .8},
        "pressure": {"field": "static", "reference": "lower_static_zero", "body_force": "explicit_both_phases"},
        "boundaries": {"upper": "poiseuille", "lower": "static_pressure", "wall": "no_slip", "lower_tangential": "zero_velocity"},
        "closure": {"frame_speed": "front_tip", "gas_volume": "pressure_constraint"},
        "mesh": {"template": "PaperCornerRefinedMesh", "film_elements": 4., "bulk_resolution": .08, "remeshing": True},
        "tolerances": {"newton": 1e-8, "temporal_error": 1e-4, "volume_relative": 1e-6, "flux_absolute": 1e-8,
            "pressure_boundary_absolute": 1e-6, "velocity_reference_relative": 1e-6, "pressure_reference_relative": 1e-6,
            "laplace_relative": .002, "sphere_radius_absolute": .002, "static_velocity_absolute": 1e-8},
        "solve": {"mode": "stationary", "initial_bond": 0., "bond_step": .1, "max_bond_steps": 32,
            "max_newton_iterations": 40, "relax_time": 8., "start_step": 1e-4},
        "output": {"cadence": 1., "write_states": True}, "completion": {"kind": "event", "value": "stationary_and_checks"}}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return {"path": str(path), "sha256": export.runner.sha256_file(path)}


@pytest.fixture
def admission(tmp_path, monkeypatch):
    case = synthetic_case()
    record = write(tmp_path / "case.json", case)
    packet = write(tmp_path / "parent/resume.json", {"software": True})
    summary = write(tmp_path / "parent/summary.json", {"corner_refinement_active": True,
        **{name: 0. for name in export.METRICS}})
    restart = {"parent_manifest": {"path": str(tmp_path / "parent/run-manifest.json")},
        "stage": {"kind": "completed_polish", "bond": .5}, "state": {"format": "portable_file"}}
    calls = []
    monkeypatch.setattr(export.runner, "require_clean_source", lambda value: calls.append("clean"))
    monkeypatch.setattr(export.runner, "require_pinned_environment", lambda value: calls.append("pin"))
    monkeypatch.setattr(export, "_source_record", lambda value: {"software": True})
    monkeypatch.setattr(export.runner, "validate_restart", lambda *a, **kw: copy.deepcopy(restart))
    monkeypatch.setattr(export.corner, "validate_variant_parent", lambda *a: {"active": True})
    monkeypatch.setattr(export.corner, "validate_qualified_summary", lambda *a: calls.append("qualified"))
    return SimpleNamespace(case=case, record=record, packet=packet, summary=summary,
        out=tmp_path / "fresh-output", calls=calls, restart=restart)


def admit(rig):
    return export.admit(Path(rig.record["path"]), rig.packet, rig.summary, rig.out, component={}, environment={})


def test_metadata_admission_never_creates_output_and_remains_blocked(admission):
    before = Path(admission.packet["path"]).read_bytes()
    result = admit(admission)
    assert result["native_execution_ready"] is False and result["blockers"]
    assert admission.calls == ["clean", "pin", "qualified"]
    assert not admission.out.exists() and Path(admission.packet["path"]).read_bytes() == before


@pytest.mark.parametrize("fault", ["digest", "occupied", "summary_path", "summary_symlink", "grading", "stage"])
def test_metadata_refusals(admission, fault):
    if fault == "digest":
        admission.packet["sha256"] = "0" * 64
    elif fault == "occupied":
        admission.out.mkdir()
    elif fault == "summary_path":
        admission.summary = write(admission.out.parent / "other.json", {"corner_refinement_active": True})
    elif fault == "summary_symlink":
        alias = admission.out.parent / "summary-alias.json"
        alias.symlink_to(admission.summary["path"])
        admission.summary = {**admission.summary, "path": str(alias)}
    elif fault == "grading":
        admission.summary = write(Path(admission.summary["path"]), {"corner_refinement_active": False})
    else:
        admission.restart["stage"]["kind"] = "pending_polish"
    with pytest.raises(ValueError):
        admit(admission)


class Node:
    def __init__(self, x):
        self.coordinates = x
        self.hanging = False
        self.hook = None
    def ndim(self): return 2
    def is_hanging(self, index=-1): return self.hanging
    def x(self, index): return self.coordinates[index]
    def value(self, index):
        if self.hook: self.hook()
        return [99., .2, -.1][index]


class Element:
    def __init__(self, nodes): self.nodes = nodes
    def nnode(self): return len(self.nodes)
    def node_pt(self, index): return self.nodes[index]
    def nvertex_node(self): return 3
    def dim(self): return 2
    def non_vertex_node_indices(self): return [1, 3, 4]
    def local_coordinate_of_node(self, index):
        return [[0., 0.], [.5, 0.], [1., 0.], [0., .5], [.5, .5], [0., 1.]][index]
    def get_field_data_list(self, name, native_slots):
        assert native_slots is True
        return [(None, -1) if name == "pressure" and i in self.non_vertex_node_indices()
                else (node, {"pressure": 0, "velocity_x": 1, "velocity_y": 2}[name])
                for i, node in enumerate(self.nodes)]


@pytest.fixture
def native():
    nodes = [Node(x) for x in [[0., 0.], [.5, 0.], [1., 0.], [0., .5], [.5, .5], [0., 1.]]]
    bulk = Element(nodes)
    class Face:
        def get_bulk_element(self): return bulk
        def dim(self): return 1
        def nnode(self): return 3
        def node_pt(self, index): return [nodes[1], nodes[0], nodes[2]][index]
        def local_coordinate_of_node(self, index): return [[0.], [-1.], [1.]][index]
    face = Face()
    roles = {"pressure": "C1", "velocity_x": "C2", "velocity_y": "C2", "mesh_x": "C2", "mesh_y": "C2"}
    mesh = SimpleNamespace(nodes=lambda: iter(nodes), elements=lambda: iter([bulk]), get_field_information=lambda: roles)
    port = SimpleNamespace(elements=lambda: iter([face]))
    problem = SimpleNamespace(get_mesh=lambda name: mesh if name == "liquid" else port,
        frame_speed=lambda: .2, state={"time": .4, "dt": [.1, .1], "bc": "init", "history": [1, 2]},
        solve=lambda: pytest.fail("numerical operation escaped denial"))
    case = synthetic_case()
    volume = model.case_geometry(case).volume
    values = {"stationary_residual_linf": 1e-10, "lower_pressure_rms": 0., "lower_flux": .1,
              "upper_flux": .1, "gas_volume": volume, "surface_volume": volume, "frame_speed": .2}
    return SimpleNamespace(problem=problem, case=case, nodes=nodes, bulk=bulk, face=face,
        roles=roles, values=values, signature=lambda problem: copy.deepcopy(problem.state))


def capture(rig, measure=None):
    return export.checked_loaded_capture(rig.problem, rig.case, rig.values,
        measure or (lambda *args: copy.deepcopy(rig.values)), rig.signature)


def test_native_slot_roles_preserve_nonstandard_order_without_plot_interpolation(native):
    result = capture(native)
    parent = result["adjacent_bulk_elements"][0]
    assert parent["fields"]["pressure"][1] is None
    assert result["full_named_port_faces"][0]["parent_local_nodes"] == [1, 0, 2]
    assert parent["reference_coordinates"][2] == [1., 0.]
    assert result["native_state_preservation_certified"] is False


@pytest.mark.parametrize("field", ["stationary_residual_linf", "lower_pressure_rms", "upper_flux", "gas_volume", "surface_volume"])
def test_each_original_gate_is_recomputed(native, field):
    values = dict(native.values)
    values[field] += 1.
    with pytest.raises(ValueError, match="numerical qualification"):
        capture(native, lambda *args: values)


@pytest.mark.parametrize("fault", ["field", "hanging", "parent", "registry", "state", "scalar", "operation"])
def test_unsupported_roles_state_and_operation_refusals(native, fault):
    if fault == "field": native.roles["pressure"] = "plot samples"
    elif fault == "hanging": native.nodes[0].hanging = True
    elif fault == "parent": native.face.get_bulk_element = lambda: object()
    elif fault == "registry": native.nodes.append(native.nodes[0])
    elif fault == "state": native.nodes[0].hook = lambda: native.problem.state.update(time=7.)
    elif fault == "scalar": native.values["frame_speed"] = .3
    else: native.nodes[0].hook = lambda: native.problem.solve()
    with pytest.raises(ValueError):
        if fault == "scalar":
            export.checked_loaded_capture(native.problem, native.case, {**native.values, "frame_speed": .2},
                lambda *a: native.values, native.signature)
        else:
            capture(native)


@pytest.mark.parametrize("check", [False, True])
def test_cli_is_metadata_only_or_refuses_before_output(admission, monkeypatch, capsys, check):
    monkeypatch.setattr(export.runner, "component_revision", dict)
    monkeypatch.setattr(export.runner, "pyoomph_revision", dict)
    args = [admission.record["path"], "--out", str(admission.out), "--parent", admission.packet["path"],
        "--parent-sha256", admission.packet["sha256"], "--summary", admission.summary["path"],
        "--summary-sha256", admission.summary["sha256"]]
    if check:
        assert export.main([*args, "--check"]) == 0
        assert json.loads(capsys.readouterr().out)["admission"]["native_execution_ready"] is False
    else:
        with pytest.raises(SystemExit) as error:
            export.main(args)
        assert error.value.code == 2
        assert "native execution disabled" in capsys.readouterr().err
    assert not admission.out.exists()


def test_uncommitted_exporter_bytes_are_not_accepted(monkeypatch):
    monkeypatch.setattr(export.runner, "_git", lambda *args: b"different source")
    with pytest.raises(ValueError, match="extractor itself must be committed"):
        export._source_record({"head": "1" * 40})


def test_after_export_gate_failure_is_not_hidden(native):
    calls = []
    def measure(*args):
        values = copy.deepcopy(native.values)
        if calls:
            values["lower_pressure_rms"] = 1.
        calls.append(True)
        return values
    with pytest.raises(ValueError, match="numerical qualification"):
        capture(native, measure)
    assert len(calls) == 2


def test_operation_guard_restores_method_ownership_on_failure(native):
    original = native.problem.solve
    with pytest.raises(ValueError, match="numerical operation attempted"), export.deny_operations(native.problem):
        native.problem.solve()
    assert native.problem.solve is original


def test_prospective_adapter_uses_no_profile_plotting_or_numerical_solve_call():
    tree = ast.parse(Path(export.__file__).read_text())
    names = {node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
             for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, (ast.Name, ast.Attribute))}
    assert {"build_problem", "initialise", "load_state"} <= names
    assert not names & {"solve", "run", "force_remesh", "solve_eigenproblem", "_restore_state",
                        "_load_stationary_restart", "interface_polyline", "to_numpy", "get_cached_mesh_data"}


def test_operation_guard_cleanup_failure_is_not_reported_as_success():
    class Problem:
        def solve(self):
            pytest.fail("native operation called")
        def __delattr__(self, name):
            if name == "solve":
                raise OSError("mock operation-guard cleanup failure")
            return super().__delattr__(name)
    with pytest.raises(OSError, match="operation-guard cleanup failure"), export.deny_operations(Problem()):
        pass


@pytest.fixture
def adapter(native, tmp_path, monkeypatch):
    """Every native getter/load/restore/assembly boundary below is a Python fake."""
    p = native.problem
    mesh = tmp_path / "parent" / "mesh.msh"
    mesh.parent.mkdir()
    mesh.write_bytes(b"synthetic mesh, no native geometry")
    state = mesh.parent / "state.dump"
    state.write_bytes(b"synthetic opaque state, never a native dump")
    template = type("PaperCornerRefinedMesh", (), {})()
    template.corner_refinement_active = True
    template._meshfile = str(mesh)
    template._get_template = lambda: template
    p.case = copy.deepcopy(native.case)
    p._paper_mesh_template = template
    p._last_bc_setting = "init"
    p._first_step, p._taken_already_an_unsteady_step, p._last_step_was_stationary = True, False, True
    p._suggested_next_dt, p.eigen_data_in_states = .12, False
    p._meshtemplate_list, p._meshdict, p._interfacemeshes, p._hooks = [template], {"liquid": object()}, [object(), object()], []
    p._domains_remesh_on_inversion = {template}
    p.is_distributed = lambda: False
    p.state.update(dofs=[.1, .2], mask=[False, True], pins=[.3], params={"Ca_in": .02, "Bo": .5})
    p.get_current_dofs = lambda: (p.state["dofs"], p.state["mask"])
    p.get_current_pinned_values = lambda positions: p.state["pins"]
    p.get_current_time = lambda **kwargs: p.state["time"]
    p.get_global_parameter = lambda name: SimpleNamespace(value=p.state["params"][name])
    p.is_normal_mode_stability_set_up = lambda: False
    p._azimuthal_mode_param_m = None
    p.get_dof_description = lambda: ([0, 1], ["liquid/velocity_x", "liquid/mesh_y"])
    p.ndof = lambda: 2
    class Stepper:
        steady = True
        def is_steady(self): return self.steady
        def make_steady(self): self.steady = True
        def undo_make_steady(self): self.steady = False
        def time_pt(self): return self
        def ndt(self): return len(p.state["dt"])
        def dt(self, index): return p.state["dt"][index]
        def get_num_unsteady_steps_done(self): return 3
    p.timestepper = Stepper()
    p.ntime_stepper = lambda: 1
    p.time_stepper_pt = lambda index=0: p.timestepper
    p._snapshot_state = lambda: json.dumps(p.state, sort_keys=True).encode()
    loads = []
    def load(source, **kwargs):
        loads.append((source, kwargs))
        p._interfacemeshes = list(p._interfacemeshes)  # a186 recreates the list on EVERY load.
        if hasattr(source, "read"):
            p.state = json.loads(source.read())
        # Model the documented conditional normalisation, not an inference
        # about any original producer process's Python attributes.
        p._first_step, p._taken_already_an_unsteady_step, p._last_step_was_stationary = False, True, False
    p.load_state = load
    monkeypatch.setattr(export.runner, "snapshot_bc_cache_signature", lambda data, **kwargs: {
        "bc_cache_marker": p._last_bc_setting, "sha256": export.hashlib.sha256(data).hexdigest(),
        "payload_sha256": export.hashlib.sha256(data).hexdigest()})
    monkeypatch.setattr(export.runner, "_state_mesh_entries", lambda stream: [(0, 0, os.path.relpath(mesh, Path.cwd()))])
    native.values.update(lower_port_area=1., lower_pressure_squared_integral=0.)
    monkeypatch.setattr(export, "_native_measure", lambda *args: copy.deepcopy(native.values))
    baseline = export.loaded_baseline(p)[0]
    # Independent producer schema: _stationary_state_signature's field names
    # and array format, without copying the consumer's loaded baseline.
    import numpy as np
    def array(value):
        raw = np.asarray(value)
        return {"shape": list(raw.shape), "dtype": str(raw.dtype),
                "sha256": export.hashlib.sha256(raw.tobytes()).hexdigest()}
    producer = {"arrays": {name: array(value) for name, value in {
        "free_dofs": p.state["dofs"], "positional_dof_mask": p.state["mask"],
        "pinned_values_with_positions": p.state["pins"], "interface_z": [0., 1.], "interface_r": [.3, .2]}.items()},
        "serialized_state": {"bc_cache_marker": "init", "sha256": export.hashlib.sha256(p._snapshot_state()).hexdigest(),
                             "payload_sha256": export.hashlib.sha256(p._snapshot_state()).hexdigest()},
        "parameters": {"Ca_in": .02, "Bo": .5}, "volume": native.values["gas_volume"],
        "frame_speed": native.values["frame_speed"], "time": .4, "bc_cache_marker": "init",
        "layout": model.stationary_layout(p, False)}
    restart = {"state": {"path": str(state), "sha256": export.runner.sha256_file(state)},
        "meshes": [{"path": str(mesh), "sha256": export.runner.sha256_file(mesh), "stored_path": "mesh.msh"}],
        "roundtrip": {"after": producer}, "stage": {"ca_in": .02, "bond": .5, "bc_mode": "init"}}
    declaration = {"restart": restart, "case": copy.deepcopy(native.case), "producer_scalars": copy.deepcopy(native.values)}
    monkeypatch.setattr(export.runner, "verify_restart_artifacts", lambda value: [
        export.runner._bound_file(record, Path("/")) for record in (value["state"], *value["meshes"])])
    return SimpleNamespace(native=native, problem=p, declaration=declaration, loads=loads,
        root=tmp_path, mesh=mesh, state=state, baseline=baseline,
        owned={"state": restart["state"], "mesh_exchange": {"mesh.msh": str(mesh)}})


def loaded_capture(rig, check=lambda: None):
    with export.deny_operations(rig.problem):
        return export.capture_owned_loaded(rig.problem, rig.declaration, rig.owned, check)


def test_owned_copies_are_exact_and_parent_bytes_stay_immutable(adapter):
    parents = [adapter.state.read_bytes(), adapter.mesh.read_bytes()]
    owned = export.copy_owned_inputs(adapter.declaration, adapter.root / "owned")
    assert [Path(owned["state"]["path"]).read_bytes(), Path(owned["meshes"][0]["path"]).read_bytes()] == parents
    assert Path(owned["state"]["path"]) != adapter.state
    assert adapter.state.read_bytes() == parents[0] and adapter.mesh.read_bytes() == parents[1]
    with pytest.raises(FileExistsError):
        export.copy_owned_inputs(adapter.declaration, adapter.root / "owned")


def test_adapter_restores_only_observed_loaded_flags_and_live_relative_mesh_identity(adapter):
    result = loaded_capture(adapter)
    assert result["loaded_state_preservation"]["verified"] is True
    assert result["loaded_state_preservation"]["original_process_lifecycle_equivalence"] == "UNESTABLISHED NONCLAIM"
    assert adapter.problem._last_step_was_stationary is False
    assert adapter.problem._first_step is False and adapter.problem._taken_already_an_unsteady_step is True
    mapping = adapter.loads[-1][1]["additional_info"]["exchange_msh_file"]
    relative = os.path.relpath(adapter.mesh, Path.cwd())
    assert mapping == {relative: relative}  # Absolute spelling would trigger a template reload at a186.
    reference = result["loaded_state_preservation"]["baseline"]["snapshot_mesh_references"][0]
    assert reference["snapshot_reference_spelling"] == relative
    assert reference["resolved_path"] == str(adapter.mesh)
    assert reference["sha256"] == export.runner.sha256_file(adapter.mesh)
    assert export.loaded_baseline(adapter.problem)[0]["registries"] == adapter.baseline["registries"]
    assert result["native_producer_integrals_before"]["lower_port_area"] == 1.


@pytest.mark.parametrize("fault", ["dofs", "mask", "pins", "time", "forcing", "bc", "case", "grading", "layout"])
def test_static_parent_correspondence_is_mandatory(adapter, fault):
    if fault in {"dofs", "mask", "pins"}:
        adapter.problem.state[fault].append(9)
    elif fault == "time": adapter.problem.state["time"] = .9
    elif fault == "forcing": adapter.problem.state["params"]["Bo"] = .6
    elif fault == "bc": adapter.problem._last_bc_setting = "stationary"
    elif fault == "case": adapter.problem.case["mesh"]["film_elements"] = 5.
    elif fault == "grading": adapter.problem._paper_mesh_template.corner_refinement_active = False
    else: adapter.problem.get_dof_description = lambda: ([1, 0], ["liquid/velocity_x", "liquid/mesh_y"])
    with pytest.raises(ValueError):
        loaded_capture(adapter)


def test_parent_full_payload_difference_is_diagnostic_while_loaded_history_is_preserved(adapter):
    adapter.problem.state["history"].append(17)
    adapter.problem._run_statement_endtime = None
    adapter.problem._loaded_run_statement_endtime = 8.
    result = loaded_capture(adapter)
    correspondence = result["static_parent_correspondence"]
    assert correspondence["parent_loaded_payload_equal"] is False
    assert correspondence["parent_full_history_process_equivalence"] == "UNESTABLISHED NONCLAIM"
    assert result["loaded_state_preservation"]["verified"] is True
    assert adapter.problem.state["history"] == [1, 2, 17]
    assert adapter.problem._run_statement_endtime is None
    assert adapter.problem._loaded_run_statement_endtime == 8.


@pytest.mark.parametrize("fault", ["history", "dt", "flags", "registry", "case", "raw_integral"])
def test_post_capture_mutation_fails_and_restoration_does_not_hide_failure(adapter, fault):
    original = export.collect_native_slots
    def mutate(problem, case):
        result = original(problem, case)
        if fault == "history": problem.state["history"].append(42)
        elif fault == "dt": problem.state["dt"][0] = 7.
        elif fault == "flags": problem._last_step_was_stationary = True
        elif fault == "registry": problem._domains_remesh_on_inversion.add(object())
        elif fault == "case": problem.case["mesh"]["film_elements"] = 7.
        else: adapter.native.values["lower_port_area"] = 2.
        return result
    from unittest.mock import patch
    with patch.object(export, "collect_native_slots", mutate), pytest.raises(ValueError):
        loaded_capture(adapter)
    if fault in {"history", "dt", "flags"}:
        assert export.loaded_baseline(adapter.problem)[0]["arrays"] == adapter.baseline["arrays"]
        assert adapter.problem.state["history"] == [1, 2]
        assert adapter.problem._last_step_was_stationary is False
    if fault == "registry":
        assert len(adapter.problem._domains_remesh_on_inversion) == 2  # No trimming to pass.


def test_restore_failure_preserves_primary_error_and_records_cleanup(adapter, monkeypatch):
    original = adapter.problem.load_state
    def load(source, **kwargs):
        if hasattr(source, "read"):
            raise OSError("mock restore refusal")
        return original(source, **kwargs)
    monkeypatch.setattr(adapter.problem, "load_state", load)
    monkeypatch.setattr(export, "collect_native_slots", lambda *args: (_ for _ in ()).throw(ValueError("primary export fault")))
    with pytest.raises(ValueError, match="primary export fault") as error:
        loaded_capture(adapter)
    assert any("mock restore refusal" in note for note in error.value.__notes__)


def test_numerical_attempt_during_initial_load_is_intercepted(adapter, monkeypatch):
    monkeypatch.setattr(adapter.problem, "load_state", lambda *args, **kwargs: adapter.problem.solve())
    with pytest.raises(ValueError, match="numerical operation attempted"):
        loaded_capture(adapter)


def test_serial_capture_refuses_distributed_loaded_ownership(adapter):
    adapter.problem.is_distributed = lambda: True
    with pytest.raises(ValueError, match="distributed ownership"):
        loaded_capture(adapter)


def test_snapshot_alias_spelling_is_not_normalized_away(adapter, monkeypatch):
    relative = os.path.relpath(adapter.mesh, Path.cwd())
    monkeypatch.setattr(export.runner, "_state_mesh_entries", lambda stream: [(0, 0, "./" + relative)])
    with pytest.raises(ValueError, match="actual live template mesh"):
        export.loaded_baseline(adapter.problem)


def test_deadline_failure_withholds_further_native_cleanup(adapter):
    calls = []
    def check():
        calls.append(True)
        if len(calls) >= 3:
            raise ValueError("mock deadline expired")
    with pytest.raises(ValueError, match="mock deadline expired") as error:
        loaded_capture(adapter, check)
    assert len(adapter.loads) == 1
    assert any("native cleanup withheld" in note for note in error.value.__notes__)


def deadline_record(rig, stop=None):
    declaration = rig.declaration
    for name in ("exporter", "case_record", "packet", "summary", "component", "environment"):
        declaration.setdefault(name, {"synthetic": name})
    value = {"schema": "herrada-static-port-deadline-v1", "not_after_utc":
        (stop or (datetime.now(UTC) + timedelta(minutes=1))).isoformat(), "output": str(rig.root / "output")}
    value.update({name: declaration[name] for name in ("exporter", "packet", "summary", "component", "environment")})
    value["case"] = declaration["case_record"]
    return write(rig.root / "deadline.json", value)


@pytest.mark.parametrize("fault", ["expired", "hash", "binding", "timezone", "changed"])
def test_deadline_requires_separate_unchanged_exact_binding(adapter, fault):
    record = deadline_record(adapter, datetime.now(UTC) - timedelta(seconds=1) if fault == "expired" else None)
    if fault == "hash": record["sha256"] = "0" * 64
    if fault == "binding": adapter.declaration["exporter"] = {"changed": True}
    if fault == "timezone":
        value = json.loads(Path(record["path"]).read_text())
        value["not_after_utc"] = "2100-01-01T00:00:00"
        record = write(Path(record["path"]), value)
    if fault == "changed": Path(record["path"]).write_text("{}")
    with pytest.raises(ValueError):
        export.deadline_check(record, adapter.declaration, adapter.root / "output")


@pytest.fixture
def execution(adapter, monkeypatch):
    record = deadline_record(adapter)
    monkeypatch.setattr(export.runner, "require_clean_source", lambda value: None)
    monkeypatch.setattr(export.runner, "require_pinned_environment", lambda value: None)
    monkeypatch.setattr(export.runner, "component_revision", lambda: copy.deepcopy(adapter.declaration["component"]))
    monkeypatch.setattr(export.runner, "pyoomph_revision", lambda: copy.deepcopy(adapter.declaration["environment"]))
    monkeypatch.setattr(export, "_source_record", lambda value: adapter.declaration["exporter"])
    actual = export._bound
    monkeypatch.setattr(export, "_bound", lambda value: actual(value) if value == record else (None, {}))
    @contextmanager
    def session(declaration, runtime, audit):
        yield adapter.problem
    return SimpleNamespace(rig=adapter, deadline=record, session=session, out=adapter.root / "output")


def test_execute_publishes_only_after_successful_context_exit(execution):
    rig = execution.rig
    result = export.execute(rig.declaration, execution.out, execution.deadline, session=execution.session)
    assert result["status"] == "static_capture_verified"
    assert json.loads((execution.out / "capture.json").read_text())["problem_context_exit_verified"] is True
    assert not (execution.out / "failure.json").exists()


def test_context_exit_failure_withholds_success_and_retains_owned_evidence(execution):
    @contextmanager
    def broken(*args):
        yield execution.rig.problem
        raise OSError("mock context exit failure")
    with pytest.raises(OSError, match="mock context exit failure"):
        export.execute(execution.rig.declaration, execution.out, execution.deadline, session=broken)
    assert not (execution.out / "capture.json").exists()
    failure = json.loads((execution.out / "failure.json").read_text())
    assert failure["status"] == "failed" and failure["success_path_present"] is False
    assert (execution.out / "owned-inputs/state.dump").is_file()


@pytest.mark.parametrize("fault", ["source", "parent", "owned"])
def test_execution_rechecks_source_parent_and_owned_bytes_at_boundaries(execution, monkeypatch, fault):
    rig = execution.rig
    @contextmanager
    def changed(*args):
        if fault == "source":
            monkeypatch.setattr(export, "_source_record", lambda value: {"changed": True})
        elif fault == "parent": rig.state.write_bytes(b"parent changed")
        else: (execution.out / "owned-inputs/state.dump").write_bytes(b"copy changed")
        yield rig.problem
    with pytest.raises(ValueError):
        export.execute(rig.declaration, execution.out, execution.deadline, session=changed)
    assert not rig.loads
    assert not (execution.out / "capture.json").exists()
    assert (execution.out / "failure.json").is_file()


def test_export_operation_attempt_is_retained_across_nested_guard_audits(execution):
    execution.rig.native.nodes[0].hook = lambda: execution.rig.problem.solve()
    with pytest.raises(ValueError, match="numerical operation attempted"):
        export.execute(execution.rig.declaration, execution.out, execution.deadline, session=execution.session)
    failure = json.loads((execution.out / "failure.json").read_text())
    assert failure["zero_operation_attempts"] == ["solve"]
    assert not (execution.out / "capture.json").exists()


def test_occupied_output_is_never_deleted(execution):
    execution.out.mkdir()
    other = execution.out / "unowned.txt"
    other.write_text("retain")
    with pytest.raises(ValueError, match="occupied"):
        export.execute(execution.rig.declaration, execution.out, execution.deadline, session=execution.session)
    assert other.read_text() == "retain"


def test_failure_receipt_collision_preserves_unowned_file_and_primary(execution):
    @contextmanager
    def broken(*args):
        (execution.out / "failure.json").write_text("unowned failure marker")
        raise ValueError("primary session failure")
        yield
    with pytest.raises(ValueError, match="primary session failure") as error:
        export.execute(execution.rig.declaration, execution.out, execution.deadline, session=broken)
    assert (execution.out / "failure.json").read_text() == "unowned failure marker"
    assert any("failure receipt cleanup failed" in note for note in error.value.__notes__)


def test_body_error_remains_primary_when_context_exit_also_fails(execution, monkeypatch):
    @contextmanager
    def broken(*args):
        try:
            yield execution.rig.problem
        finally:
            raise OSError("secondary context exit fault")
    monkeypatch.setattr(export, "collect_native_slots", lambda *args: (_ for _ in ()).throw(ValueError("primary body fault")))
    with pytest.raises(ValueError, match="primary body fault") as error:
        export.execute(execution.rig.declaration, execution.out, execution.deadline, session=broken)
    assert any("secondary context exit fault" in note for note in error.value.__notes__)
    failure = json.loads((execution.out / "failure.json").read_text())
    assert "primary body fault" in failure["primary_error"]
    assert any("secondary context exit fault" in note for note in failure["cleanup_errors"])
    assert not (execution.out / "capture.json").exists()


def test_guard_cleanup_preserves_primary_failure_as_primary():
    class Problem:
        def solve(self): pass
        def __delattr__(self, name):
            raise OSError("cleanup fault")
    with (pytest.raises(ValueError, match="original failure") as error,
          export.deny_operations(Problem())):
        raise ValueError("original failure")
    assert "cleanup fault" in error.value.__notes__[0]


def test_swallowed_forbidden_attempt_still_refuses_success(native):
    audit = []
    with pytest.raises(ValueError, match="attempt was intercepted"), export.deny_operations(native.problem, audit):
        try:
            native.problem.solve()
        except ValueError:
            pass
    assert audit == ["solve"]


def test_success_write_failure_removes_only_owned_incomplete_file(tmp_path):
    path = tmp_path / "capture.json"
    with pytest.raises(ValueError):
        export._publish_capture(path, {"invalid": float("nan")})
    assert not path.exists()
    path.write_text("unowned")
    with pytest.raises(FileExistsError):
        export._publish_capture(path, {"status": "success"})
    assert path.read_text() == "unowned"


@pytest.mark.parametrize("phase", ["constructor", "initialise", "load", "assembly", "exit"])
def test_native_session_guards_entire_future_lifecycle_without_native_imports(tmp_path, monkeypatch, phase):
    class Problem:
        def __init__(self):
            if phase == "constructor": self.solve()
        def __enter__(self): return self
        def __exit__(self, *args):
            if phase == "exit": self.solve()
        def solve(self): pytest.fail("numerical operation escaped lifecycle guard")
        def set_output_directory(self, value): pass
        def set_linear_solver(self, value): pass
        def set_c_compiler(self, value): pass
        def initialise(self):
            assert self.initial_adaption_steps == 0 and self.project_initial_conditions is False
            if phase == "initialise": self.solve()
        def is_distributed(self): return False
        def load_state(self): self.solve()
        def get_residuals(self): self.solve()
    monkeypatch.setattr(export, "_native_runtime_api", lambda: (1, Problem))
    monkeypatch.setattr(export.model, "build_problem", lambda *args, **kwargs: Problem())
    declaration = {"case": {}, "restart": {"stage": {"bond": .5}}}
    audit = []
    original = Problem.solve
    with (pytest.raises(ValueError, match="numerical operation attempted"),
          export.native_session(declaration, tmp_path, audit) as problem):
        if phase == "load": problem.load_state()
        if phase == "assembly": problem.get_residuals()
    assert Problem.solve is original and audit


def test_load_after_remesh_notification_is_separate_from_physical_remeshing(native):
    calls = []
    native.problem.actions_after_remeshing = lambda: calls.append("load notification")
    native.problem.actions_before_remeshing = lambda *args: pytest.fail("physical remesh escaped guard")
    with export.deny_operations(native.problem):
        native.problem.actions_after_remeshing()
    assert calls == ["load notification"]
    with pytest.raises(ValueError, match="actions_before_remeshing"), export.deny_operations(native.problem):
        native.problem.actions_before_remeshing([])


def test_native_session_refuses_multiple_mpi_ranks_before_construction(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "_native_runtime_api", lambda: (2, object))
    monkeypatch.setattr(export.model, "build_problem", lambda *args, **kwargs: pytest.fail("constructed under MPI"))
    with pytest.raises(ValueError, match="serial native enumeration"), export.native_session({}, tmp_path, []):
        pass


def test_interface_list_recreation_preserves_ordered_members_and_is_recorded(adapter):
    members = tuple(adapter.problem._interfacemeshes)
    result = loaded_capture(adapter)
    assert all(value is old for value, old in zip(adapter.problem._interfacemeshes, members, strict=True))
    changes = result["loaded_state_preservation"]["registry_container_changes"]
    assert changes and all(value["registry"] == "_interfacemeshes" for value in changes)
    assert result["loaded_state_preservation"]["temporary_identity_anchors_released"] is True


@pytest.mark.parametrize("fault", ["member", "order", "stepper", "template"])
def test_restoration_rejects_replaced_native_objects_without_repairing_them(adapter, monkeypatch, fault):
    original = adapter.problem.load_state
    def load(source, **kwargs):
        original(source, **kwargs)
        if hasattr(source, "read"):
            if fault == "member": adapter.problem._interfacemeshes[0] = object()
            elif fault == "order": adapter.problem._interfacemeshes.reverse()
            elif fault == "stepper": adapter.problem.timestepper = type(adapter.problem.timestepper)()
            else:
                old = adapter.problem._paper_mesh_template
                replacement = type(old)()
                replacement.__dict__.update(old.__dict__)
                old._get_template = lambda: replacement
    monkeypatch.setattr(adapter.problem, "load_state", load)
    with pytest.raises(ValueError, match="identity"):
        loaded_capture(adapter)


def test_anchors_keep_members_alive_and_release_them_without_native_calls(adapter):
    import gc
    import weakref
    class Member: pass
    member = Member()
    reference = weakref.ref(member)
    adapter.problem._hooks.append(member)
    anchors = export._IdentityAnchors(adapter.problem)
    adapter.problem._hooks.clear()
    del member
    gc.collect()
    assert reference() is not None
    with pytest.raises(ValueError, match="member count"):
        anchors.verify(adapter.problem)
    anchors.release()
    gc.collect()
    assert reference() is None and anchors.released
    assert not anchors.registries and not anchors.containers and not anchors.steppers


def test_anchors_are_released_before_owned_problem_context_exit(execution, monkeypatch):
    seen = []
    original = export._IdentityAnchors
    class Tracked(original):
        def __init__(self, problem):
            super().__init__(problem)
            seen.append(self)
    monkeypatch.setattr(export, "_IdentityAnchors", Tracked)
    @contextmanager
    def session(*args):
        yield execution.rig.problem
        assert seen and all(value.released and not value.templates and not value.steppers for value in seen)
    export.execute(execution.rig.declaration, execution.out, execution.deadline, session=session)


def test_failure_traceback_does_not_retain_native_anchors_into_context_cleanup(execution, monkeypatch):
    import gc
    import weakref
    class Member: pass
    member = Member()
    reference = weakref.ref(member)
    execution.rig.problem._interfacemeshes[0] = member
    del member
    original = export.collect_native_slots
    def replace(problem, case):
        result = original(problem, case)
        problem._interfacemeshes[0] = Member()
        return result
    monkeypatch.setattr(export, "collect_native_slots", replace)
    @contextmanager
    def session(*args):
        try:
            yield execution.rig.problem
        finally:
            gc.collect()
            assert reference() is None
    with pytest.raises(ValueError, match="identity"):
        export.execute(execution.rig.declaration, execution.out, execution.deadline, session=session)


@pytest.mark.parametrize("subject", ["method", "core"])
def test_live_method_or_core_digest_change_refuses_before_native_session(execution, monkeypatch, subject):
    changed = []
    original_copy = export.copy_owned_inputs
    def copy_inputs(*args):
        result = original_copy(*args)
        changed.append(True)
        return result
    monkeypatch.setattr(export, "copy_owned_inputs", copy_inputs)
    def component():
        value = copy.deepcopy(execution.rig.declaration["component"])
        if changed and subject == "method": value["sources"] = {"problems/paper_mesh.py": {"sha256": "changed"}}
        return value
    def environment():
        value = copy.deepcopy(execution.rig.declaration["environment"])
        if changed and subject == "core": value["native_core"] = {"sha256": "changed"}
        return value
    monkeypatch.setattr(export.runner, "component_revision", component)
    monkeypatch.setattr(export.runner, "pyoomph_revision", environment)
    @contextmanager
    def forbidden(*args):
        pytest.fail("native session entered after provenance changed")
        yield
    with pytest.raises(ValueError, match="live component or environment"):
        export.execute(execution.rig.declaration, execution.out, execution.deadline, session=forbidden)
    assert not execution.rig.loads
    assert (execution.out / "failure.json").is_file()


def test_direct_transition_speed_comes_only_from_same_bound_packet(admission):
    summary = json.loads(Path(admission.summary["path"]).read_text())
    del summary["frame_speed"]
    admission.summary = write(Path(admission.summary["path"]), summary)
    admission.restart["roundtrip"] = {"after": {"frame_speed": .23}}
    result = admit(admission)
    assert result["producer_scalars"]["frame_speed"] == .23
    assert result["producer_scalar_provenance"]["frame_speed"] == {
        "record": admission.packet, "field": "roundtrip.after.frame_speed"}


def test_summary_and_packet_speed_must_agree_when_both_present(admission):
    admission.restart["roundtrip"] = {"after": {"frame_speed": .23}}
    with pytest.raises(ValueError, match="same bound packet disagree"):
        admit(admission)


def test_missing_speed_in_both_bound_records_is_refused(admission):
    summary = json.loads(Path(admission.summary["path"]).read_text())
    del summary["frame_speed"]
    admission.summary = write(Path(admission.summary["path"]), summary)
    admission.restart["roundtrip"] = {"after": {}}
    with pytest.raises(ValueError, match="frame_speed"):
        admit(admission)


@pytest.mark.parametrize("role", ["case", "packet", "summary", "deadline"])
@pytest.mark.parametrize("fault", ["relative", "symlink", "directory"])
def test_all_external_input_roles_use_explicit_absolute_regular_nonsymlink_paths(admission, role, fault):
    original = Path(admission.record["path"])
    if fault == "relative": path = Path(os.path.relpath(original, Path.cwd()))
    elif fault == "symlink":
        path = original.parent / (role + "-alias.json")
        path.symlink_to(original)
    else: path = original.parent
    with pytest.raises(ValueError, match=role + " input"):
        if role == "deadline":
            export.deadline_check({"path": str(path), "sha256": "0" * 64}, {}, admission.out)
        elif role == "case":
            export.admit(path, admission.packet, admission.summary, admission.out, component={}, environment={})
        else:
            setattr(admission, role, {"path": str(path), "sha256": "0" * 64})
            admit(admission)
    assert not admission.out.exists()


def test_measured_failure_retains_values_stage_and_cli_exit_one(execution, monkeypatch, capsys):
    rig = execution.rig
    rig.native.values["lower_pressure_rms"] = 1.
    monkeypatch.setattr(export, "admit", lambda *args, **kwargs: rig.declaration)
    original = export.execute
    monkeypatch.setattr(export, "execute", lambda declaration, output, deadline:
        original(declaration, output, deadline, session=execution.session))
    args = [str(rig.state), "--out", str(execution.out), "--parent", str(rig.state),
        "--parent-sha256", "0" * 64, "--summary", str(rig.state), "--summary-sha256", "0" * 64,
        "--deadline", execution.deadline["path"], "--deadline-sha256", execution.deadline["sha256"]]
    assert export.main(args) == 1
    stderr = capsys.readouterr().err
    assert "capture failed:" in stderr and "ValueError(" in stderr
    assert "restoration unverified" in stderr and str(execution.out / "failure.json") in stderr
    failure = json.loads((execution.out / "failure.json").read_text())
    assert failure["scalar_observations"][0]["stage"] == "before_export"
    assert failure["scalar_observations"][0]["values"]["lower_pressure_rms"] == 1.
    assert failure["restoration"]["verified"] is False


@pytest.mark.parametrize("kind", [KeyboardInterrupt, SystemExit])
def test_interrupt_skips_native_restoration_assembly_and_snapshots(execution, monkeypatch, kind):
    rig = execution.rig
    counts = {"snapshot": 0, "measure": 0}
    snapshot, measure = rig.problem._snapshot_state, export._native_measure
    def snap():
        counts["snapshot"] += 1
        return snapshot()
    def measured(*args):
        counts["measure"] += 1
        return measure(*args)
    monkeypatch.setattr(rig.problem, "_snapshot_state", snap)
    monkeypatch.setattr(export, "_native_measure", measured)
    at_interrupt = {}
    primary = kind("stop now")
    def interrupt(*args):
        at_interrupt.update(counts)
        raise primary
    monkeypatch.setattr(export, "collect_native_slots", interrupt)
    with pytest.raises(kind) as error:
        export.execute(rig.declaration, execution.out, execution.deadline, session=execution.session)
    assert error.value is primary and counts == at_interrupt and len(rig.loads) == 1
    failure = json.loads((execution.out / "failure.json").read_text())
    assert failure["restoration"] == {"verified": False, "status": "skipped_after_interrupt"}
    assert not (execution.out / "capture.json").exists()


@pytest.mark.parametrize("field", ["free_dofs", "positional_dof_mask", "pinned_values_with_positions", "layout", "parameters", "bc_cache_marker", "time"])
def test_independent_producer_format_shared_static_fields_are_enforced(adapter, field):
    parent = adapter.declaration["restart"]["roundtrip"]["after"]
    assert set(parent) == {"arrays", "serialized_state", "parameters", "volume", "frame_speed", "time", "bc_cache_marker", "layout"}
    assert {"interface_r", "interface_z"} <= set(parent["arrays"])
    if field in parent["arrays"]: parent["arrays"][field]["sha256"] = "0" * 64
    elif field == "layout": parent[field]["ndof"] += 1
    elif field == "parameters": parent[field]["Bo"] += 1.
    elif field == "bc_cache_marker": parent[field] = "stationary"
    else: parent[field] += 1.
    with pytest.raises(ValueError, match="static parent"):
        loaded_capture(adapter)
