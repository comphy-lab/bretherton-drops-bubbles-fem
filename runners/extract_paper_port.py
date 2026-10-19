"""Owned-copy static lower-port capture; ``--check`` is metadata only.

Execution is prospective until separately admitted with exact committed source
and a SHA-bound deadline. Original-process lifecycle equivalence remains an
unestablished nonclaim, separate from preservation of the observed loaded state.

The slot collector uses a186 element Data/value-index pairs, not plotting
arrays. It retains native node/reference order and adjacent bulk associations.
No independent integration, gradient reconstruction or numerical allowance is
implemented here. A loaded-state comparison is not a native restoration proof.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
import stat
import sys
import traceback
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from problems import paper_bubble as model
from problems.paper_bubble import validate_case
from runners import paper_corner_transition as corner
from runners import run_paper_case as runner

BLOCKERS = (
    "Native slot association and loaded-state preservation have mocked verification only; separate runtime admission is required.",
    "Named-face enumeration does not certify triangle6/line3 topology or complete physical port coverage.",
)
NONCLAIMS = (
    "Original-process Python lifecycle equivalence is unestablished; documented load normalization is separate.",
    "Parent-versus-loaded full serialized history/process equivalence is unestablished; run-statement metadata may normalize on load.",
    "No qualified restart packet, dynamic/fold certificate or original-full-state equivalence is emitted.",
)
METRICS = ("stationary_residual_linf", "lower_pressure_rms", "lower_flux", "upper_flux",
           "gas_volume", "surface_volume", "frame_speed")
OPERATIONS = ("solve", "run", "force_remesh", "solve_eigenproblem", "arclength_continuation",
              "activate_bifurcation_tracking", "unsteady_newton_solve", "adaptive_unsteady_newton_solve",
              "steady_newton_solve", "newton_solve", "doubly_adaptive_unsteady_newton_solve",
              "adapt", "_adapt", "refine_uniformly", "unrefine_uniformly", "refine_eigenfunction", "output", "plot",
              "_arc_length_step", "shift_time_values", "actions_before_eigen_solve",
              "_start_bifurcation_tracking", "assemble_eigenproblem_matrices",
              "actions_before_newton_solve", "actions_before_remeshing", "actions_after_transient_solve")
LOADED_FLAGS = ("_first_step", "_taken_already_an_unsteady_step", "_last_step_was_stationary",
                "_suggested_next_dt", "_run_statement_endtime", "_loaded_run_statement_endtime",
                "_output_step", "_continue_section_step", "_continue_section_step_loaded",
                "_state_snapshot_counter", "_state_snapshot_job_id", "eigen_data_in_states",
                "_corner_transition_active", "corner_remesh_attempts", "initial_adaption_steps",
                "project_initial_conditions")
REGISTRIES = ("_domains_remesh_on_inversion", "_meshtemplate_list", "_meshdict", "_interfacemeshes", "_hooks")
RAW_MEASURES = ("lower_port_area", "lower_pressure_squared_integral")


class PortExtractionRefusal(ValueError):
    """A required data role or preservation predicate is not established."""


def _bound(record):
    _absolute_file(record.get("path"), "bound JSON")
    return corner._read_bound_json(record)


def _absolute_file(value, role):
    """Require explicit absolute regular inputs before resolving any aliases."""
    if not isinstance(value, (str, Path)) or not Path(value).is_absolute():
        raise PortExtractionRefusal(role + " input must be an explicit absolute path")
    path = Path(value)
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents):
        raise PortExtractionRefusal(role + " input must not use a symlink")
    try:
        mode = path.lstat().st_mode
    except OSError as error:
        raise PortExtractionRefusal(role + " input is unavailable: " + str(path)) from error
    if not stat.S_ISREG(mode):
        raise PortExtractionRefusal(role + " input must be a regular file")
    return path.resolve(strict=True)


def _absolute_record(record, role):
    return {**record, "path": str(_absolute_file(record.get("path"), role))}


def _source_record(component):
    path = Path(__file__).resolve()
    committed = runner._git(ROOT, "show", f"{component['head']}:runners/extract_paper_port.py")
    raw = path.read_bytes()
    if committed != raw:
        raise PortExtractionRefusal("extractor itself must be committed with these exact bytes")
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "commit": component["head"]}


def admit(case_path, packet_record, summary_record, output, *, component, environment):
    """Reuse unchanged restart/qualified-q4 contracts, without loading a state."""
    runner.require_clean_source(component)
    runner.require_pinned_environment(environment)
    exporter = _source_record(component)
    case_path = _absolute_file(case_path, "case")
    packet_record = _absolute_record(packet_record, "packet")
    summary_record = _absolute_record(summary_record, "summary")
    case_record = {"path": str(case_path), "sha256": runner.sha256_file(case_path)}
    _, case = _bound(case_record)
    case = validate_case(case)
    if case["physics"]["problem"] != "finite_gas_bubble" or case["mesh"]["template"] != "PaperCornerRefinedMesh":
        raise PortExtractionRefusal("port capture requires the unchanged finite-gas q4 case")
    out = runner.validate_output_path(Path(output), ROOT)
    if out.exists():
        raise PortExtractionRefusal("port capture output must be a fresh path")
    packet_path = runner._bound_file(packet_record, Path("/"))
    restart = runner.validate_restart(packet_path, case, case_record["sha256"],
        component=component, environment=environment, azimuthal_stability=False)
    summary_path, summary = _bound(summary_record)
    if summary_path != Path(restart["parent_manifest"]["path"]).parent / "summary.json":
        raise PortExtractionRefusal("parent summary must be canonical")
    lineage = corner.validate_variant_parent(restart, case, case_record["sha256"], summary_record["sha256"])
    corner.validate_qualified_summary(summary, case, restart)
    if (summary.get("corner_refinement_active") is not True
            or restart["stage"]["kind"] != "completed_polish"
            or restart["state"].get("format") != "portable_file"):
        raise PortExtractionRefusal("parent requires qualified portable active-q4 state")
    for name in METRICS[:-1]:
        corner._finite(summary, name)
    scalars = {name: summary[name] for name in METRICS[:-1]}
    provenance = {name: {"record": summary_record, "field": name} for name in METRICS[:-1]}
    packet_values = restart.get("roundtrip", {}).get("after", {})
    if "frame_speed" in summary:
        scalars["frame_speed"] = corner._finite(summary, "frame_speed")
        provenance["frame_speed"] = {"record": summary_record, "field": "frame_speed"}
        if "frame_speed" in packet_values and corner._finite(packet_values, "frame_speed") != scalars["frame_speed"]:
            raise PortExtractionRefusal("summary and same bound packet disagree on frame_speed")
    else:
        scalars["frame_speed"] = corner._finite(packet_values, "frame_speed")
        provenance["frame_speed"] = {"record": packet_record, "field": "roundtrip.after.frame_speed"}
    return {"schema": "herrada-qualified-port-admission-v1", "case": case,
        "case_record": case_record, "packet": packet_record, "summary": summary_record,
        "restart": restart, "corner_lineage": lineage, "producer_scalars": scalars,
        "producer_scalar_provenance": provenance,
        "exporter": exporter, "component": component, "environment": environment,
        "native_execution_ready": False, "blockers": list(BLOCKERS), "nonclaims": list(NONCLAIMS)}


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise PortExtractionRefusal("native coefficient or coordinate must be finite")
    return float(value)


def _element_record(element, node_ids):
    if element.dim() != 2:
        raise PortExtractionRefusal("adjacent bulk reference dimension is unsupported")
    nodes = [element.node_pt(i) for i in range(element.nnode())]
    if len(set(nodes)) != len(nodes) or any(node not in node_ids for node in nodes):
        raise PortExtractionRefusal("element node identity is missing or repeated")
    if any(node.is_hanging() for node in nodes):
        raise PortExtractionRefusal("hanging geometry requires an explicit constraint export")
    fields = {}
    for name in ("pressure", "velocity_x", "velocity_y"):
        pairs = element.get_field_data_list(name, True)
        if len(pairs) != len(nodes):
            raise PortExtractionRefusal("field storage slots do not follow native element nodes")
        slots = []
        for local, (data, value_index) in enumerate(pairs):
            if data is None and value_index == -1:
                slots.append(None)
                continue
            if data is not nodes[local] or value_index < 0 or nodes[local].is_hanging(value_index):
                raise PortExtractionRefusal("unsupported field ownership or hanging constraint")
            slots.append({"node": node_ids[nodes[local]], "value_index": value_index,
                          "value": _finite(data.value(value_index))})
        fields[name] = slots
    nonvertices = set(element.non_vertex_node_indices())
    if {i for i, value in enumerate(fields["pressure"]) if value is None} != nonvertices:
        raise PortExtractionRefusal("pressure slots do not establish the C1 carrier association")
    if any(value is None for name in ("velocity_x", "velocity_y") for value in fields[name]):
        raise PortExtractionRefusal("C2 velocity coefficients are incomplete")
    return {"nodes": [node_ids[node] for node in nodes],
        "reference_coordinates": [[_finite(x) for x in element.local_coordinate_of_node(i)] for i in range(len(nodes))],
        "vertex_count": element.nvertex_node(), "dimension": element.dim(), "fields": fields}


def collect_native_slots(problem, case):
    """Candidate raw-slot collector; callers must separately establish state safety."""
    bulk = problem.get_mesh("liquid")
    port = problem.get_mesh("liquid/lower")
    roles = bulk.get_field_information()
    if any(roles.get(name) != space for name, space in {
        "pressure": "C1", "velocity_x": "C2", "velocity_y": "C2", "mesh_x": "C2", "mesh_y": "C2"}.items()):
        raise PortExtractionRefusal("exact C1 pressure/C2 velocity and geometry roles are absent")
    nodes = list(bulk.nodes())
    node_ids = {node: i for i, node in enumerate(nodes)}
    elements = list(bulk.elements())
    element_ids = {element: i for i, element in enumerate(elements)}
    if len(node_ids) != len(nodes) or len(element_ids) != len(elements):
        raise PortExtractionRefusal("native registry contains repeated identities; it is not deduplicated")
    coordinates = []
    for node in nodes:
        if node.ndim() != 2 or node.is_hanging():
            raise PortExtractionRefusal("unsupported nodal geometry or hanging node")
        coordinates.append([_finite(node.x(i)) for i in range(2)])
    records, faces, seen_faces = {}, [], set()
    for face in port.elements():
        if face in seen_faces:
            raise PortExtractionRefusal("native port registry repeats an element; it is not deduplicated")
        seen_faces.add(face)
        parent = face.get_bulk_element()
        if parent not in element_ids or face.dim() != 1:
            raise PortExtractionRefusal("lower-port face lacks its actual adjacent bulk identity")
        index = element_ids[parent]
        if index not in records:
            records[index] = _element_record(parent, node_ids)
        parent_nodes = [parent.node_pt(i) for i in range(parent.nnode())]
        face_nodes = [face.node_pt(i) for i in range(face.nnode())]
        if any(node not in parent_nodes for node in face_nodes):
            raise PortExtractionRefusal("face-node to parent-node association is incomplete")
        faces.append({"bulk_element": index, "nodes": [node_ids[node] for node in face_nodes],
            "parent_local_nodes": [parent_nodes.index(node) for node in face_nodes],
            "reference_coordinates": [[_finite(x) for x in face.local_coordinate_of_node(i)] for i in range(face.nnode())]})
    if not faces:
        raise PortExtractionRefusal("the complete named lower port is empty")
    speed = _finite(problem.frame_speed())
    return {"schema": "herrada-native-port-slots-candidate-v1", "field_roles": roles,
        "coordinates_solver_r_z": coordinates, "adjacent_bulk_elements": records, "full_named_port_faces": faces,
        "reference_order": "native node_pt/local_coordinate_of_node order; no triangle6/line3 assumption",
        "units": {"length": "R0", "pressure": "gamma/R0", "velocity": "gamma/mu_liquid"},
        "frame_speed_solver": speed, "wall_axial_velocity": -speed,
        "pressure_datum": "zero static pressure; no subtraction or excluded port interval",
        "tube_radius_solver": case["physics"]["r_tube"], "native_state_preservation_certified": False}


@contextmanager
def deny_operations(problem, audit=None):
    """Intercept prospective high-level operations; no zero-work claim from mocks."""
    saved, cleanup = {}, []
    audit = [] if audit is None else audit
    primary = None
    def forbidden(name):
        def refuse(*args, **kwargs):
            audit.append(name)
            raise PortExtractionRefusal("numerical operation attempted during read-only capture: " + name)
        return refuse
    try:
        for name in OPERATIONS:
            if hasattr(problem, name):
                local = name in vars(problem)
                saved[name] = (local, vars(problem)[name] if local else None)
                setattr(problem, name, forbidden(name))
        yield
        if audit:
            raise PortExtractionRefusal("forbidden operation attempt was intercepted: " + repr(audit))
    except BaseException as error:
        primary = error
        raise
    finally:
        for name, (local, method) in saved.items():
            try:
                if local:
                    setattr(problem, name, method)
                else:
                    delattr(problem, name)
            except BaseException as error:  # noqa: BLE001 - finish all guard restorations, then report.
                cleanup.append(repr(error))
        if cleanup:
            if primary is not None:
                primary.add_note("operation guard cleanup failed: " + repr(cleanup))
            else:
                raise OSError("operation-guard cleanup failure: " + repr(cleanup))


def checked_loaded_capture(problem, case, producer, measure, signature, *, audit=None, observations=None):
    """Testable loaded-state contract, not a parent loader/restoration adapter."""
    with deny_operations(problem, audit):
        before = signature(problem)
        first = measure(problem, case)
        _observe_scalars(observations, "before_export", first)
        corner.qualification_measures(first, case)
        if any(first[name] != producer[name] for name in METRICS):
            raise PortExtractionRefusal("loaded native scalars do not exactly reproduce the bound parent")
        result = collect_native_slots(problem, case)
        last = measure(problem, case)
        _observe_scalars(observations, "after_export", last)
        corner.qualification_measures(last, case)
        if (any(last[name] != producer[name] for name in METRICS)
                or any(first.get(name) != last.get(name) for name in RAW_MEASURES)
                or signature(problem) != before):
            raise PortExtractionRefusal("native scalars or full loaded-state signature changed")
        return {**result, "native_producer_integrals_before": first, "native_producer_integrals_after": last}


def _observe_scalars(observations, stage, values):
    if observations is None:
        return
    measured = {}
    for name in (*METRICS, *RAW_MEASURES):
        if name in values:
            value = values[name]
            measured[name] = value if isinstance(value, (int, float)) and math.isfinite(value) else repr(value)[:240]
    observations.append({"stage": stage, "values": measured})


def _array_record(value):
    import numpy as np
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise PortExtractionRefusal("object arrays cannot establish native value identity")
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest()}


class _IdentityAnchors:
    """Keep native wrappers alive until every identity check has finished."""

    def __init__(self, problem):
        self.registries = {}
        self.containers = []
        self.container_changes = []
        self.handles = self.templates = self.steppers = ()
        self.released = False
        try:
            for name in REGISTRIES:
                registry = getattr(problem, name)
                members = tuple(registry.items()) if isinstance(registry, dict) else tuple(registry)
                self.registries[name] = (registry, members)
                self.containers.append(registry)
            self.handles = tuple(problem._meshtemplate_list)
            self.templates = tuple(handle._get_template() for handle in self.handles)
            self.steppers = tuple(problem.time_stepper_pt(i) for i in range(problem.ntime_stepper()))
        except BaseException:
            self.release()
            raise

    def verify(self, problem):
        if self.released:
            raise PortExtractionRefusal("identity anchors were released before verification")
        for name, (original, members) in self.registries.items():
            current = getattr(problem, name)
            if name != "_interfacemeshes" and current is not original:
                raise PortExtractionRefusal("registry container identity changed: " + name)
            if type(current) is not type(original) or len(current) != len(members):
                raise PortExtractionRefusal("registry type or member count changed: " + name)
            if isinstance(current, dict):
                same = all(key == old_key and value is old_value
                           for (key, value), (old_key, old_value) in zip(current.items(), members, strict=True))
            elif isinstance(current, (set, frozenset)):
                same = all(any(value is old for value in current) for old in members)
            else:
                same = all(value is old for value, old in zip(current, members, strict=True))
            if not same:
                raise PortExtractionRefusal("exact registry member identity/order changed: " + name)
            if name == "_interfacemeshes" and not any(current is value for value in self.containers):
                self.container_changes.append({"registry": name, "original_container": id(original),
                                               "observed_container": id(current),
                                               "semantics": "a186 rebuild_global_mesh_from_list recreates list; ordered members identical"})
                self.containers.append(current)
        if (len(problem._meshtemplate_list) != len(self.handles)
                or any(handle is not old for handle, old in zip(problem._meshtemplate_list, self.handles, strict=True))
                or any(handle._get_template() is not old for handle, old in zip(self.handles, self.templates, strict=True))
                or problem.ntime_stepper() != len(self.steppers)
                or any(problem.time_stepper_pt(i) is not old for i, old in enumerate(self.steppers))):
            raise PortExtractionRefusal("native handle, template or stepper identity changed")

    def release(self):
        self.registries.clear()
        self.containers.clear()
        self.handles = self.templates = self.steppers = ()
        self.released = True


def _clear_completed_failure_frames(error):
    """Drop traceback-local native anchors while retaining failures and locations."""
    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        traceback.clear_frames(current.__traceback__)
        pending.extend((current.__cause__, current.__context__))


def _registry_record(problem):
    """Diagnostic IDs are backed by strong references and separate is checks."""
    result = {}
    for name in REGISTRIES:
        registry = getattr(problem, name)
        if isinstance(registry, dict):
            members = [(str(key), id(value)) for key, value in registry.items()]
        elif isinstance(registry, (set, frozenset)):
            members = sorted(id(value) for value in registry)
        else:
            members = [id(value) for value in registry]
        result[name] = {"members": members}
        if name == "_interfacemeshes":
            result[name]["container_semantics"] = "a186 list recreation permitted; ordered member identity required"
        else:
            result[name]["identity"] = id(registry)
    return result


def _loaded_observations(problem, anchors):
    anchors.verify(problem)
    dofs, mask = problem.get_current_dofs()
    template = problem._paper_mesh_template._get_template()
    return {"arrays": {name: _array_record(value) for name, value in {
                "free_dofs": dofs, "positional_dof_mask": mask,
                "pinned_values_with_positions": problem.get_current_pinned_values(True)}.items()},
            "layout": model.stationary_layout(problem, False),
            "parameters": {name: _finite(problem.get_global_parameter(name).value) for name in ("Ca_in", "Bo")},
            "bc_cache_marker": problem._last_bc_setting,
            "case": copy.deepcopy(problem.case),
            "template": {"type": type(template).__name__,
                         "corner_refinement_active": template.corner_refinement_active,
                         "declared_corner_refinement_active": problem._paper_mesh_template.corner_refinement_active},
            "python_flags": {name: copy.deepcopy(getattr(problem, name)) for name in LOADED_FLAGS if hasattr(problem, name)},
            "time": _finite(problem.get_current_time(dimensional=False, as_float=True)),
            "steppers": [{"identity": id(stepper), "steady": stepper.is_steady(),
                          "dts": [_finite(stepper.time_pt().dt(i)) for i in range(stepper.time_pt().ndt())]}
                         for stepper in (problem.time_stepper_pt(i) for i in range(problem.ntime_stepper()))],
            "unsteady_steps": problem.timestepper.get_num_unsteady_steps_done(),
            "live_mesh_references": [{"handle_identity": id(handle), "template_identity": id(handle._get_template()),
                 "live_filename": handle._get_template()._meshfile,
                 "memory_reference_spelling": os.path.relpath(handle._get_template()._meshfile, Path.cwd()),
                 "resolved_path": str(Path(handle._get_template()._meshfile).resolve(strict=True)),
                 "sha256": runner.sha256_file(Path(handle._get_template()._meshfile))}
                for handle in problem._meshtemplate_list if handle._get_template()._meshfile is not None],
            "registries": _registry_record(problem)}


def loaded_baseline(problem, *, anchors=None):
    """Capture after actual load; never visit profile/plotting interpolation helpers."""
    owned_anchors = anchors is None
    anchors = _IdentityAnchors(problem) if owned_anchors else anchors
    try:
        return _anchored_baseline(problem, anchors)
    finally:
        if owned_anchors:
            anchors.release()


def _anchored_baseline(problem, anchors):
    before = _loaded_observations(problem, anchors)
    setting = problem.eigen_data_in_states
    try:
        problem.eigen_data_in_states = True
        snapshot = problem._snapshot_state()
    finally:
        problem.eigen_data_in_states = setting
    if not isinstance(snapshot, bytes):
        raise PortExtractionRefusal("loaded-state snapshot must be an in-memory byte stream")
    serialized = runner.snapshot_bc_cache_signature(snapshot, mesh_reference_base=Path.cwd())
    after = _loaded_observations(problem, anchors)
    if before != after or serialized["bc_cache_marker"] != before["bc_cache_marker"]:
        raise PortExtractionRefusal("snapshot capture changed the loaded observations or BC cache marker")
    exchange = {}
    references = []
    for _, _, reference in runner._state_mesh_entries(io.BytesIO(snapshot)):
        path = (Path.cwd() / reference).resolve(strict=True)
        matches = [value for value in before["live_mesh_references"]
                   if value["memory_reference_spelling"] == reference and value["resolved_path"] == str(path)]
        if len(matches) != 1:
            raise PortExtractionRefusal("snapshot mesh reference does not name an actual live template mesh")
        # mesh.py:570-575 compares the RELATIVE spelling even when loading a
        # memory stream. An absolute replacement would force a fresh template
        # and grow registries despite naming the same file. Preserve exactly
        # the live relative filename; never repair a registry after the fact.
        exchange[reference] = matches[0]["memory_reference_spelling"]
        references.append({"snapshot_reference_spelling": reference, **matches[0]})
    return {**before, "serialized_state": serialized, "snapshot_mesh_references": references}, snapshot, exchange


def validate_static_parent(baseline, declaration):
    """Compare recorded static state without asserting original Python flags."""
    restart = declaration["restart"]
    parent = restart["roundtrip"]["after"]
    for name in ("free_dofs", "positional_dof_mask", "pinned_values_with_positions"):
        if baseline["arrays"][name] != parent["arrays"][name]:
            raise PortExtractionRefusal("loaded static parent array differs: " + name)
    for name in ("layout", "parameters", "bc_cache_marker", "time"):
        if baseline[name] != parent[name]:
            raise PortExtractionRefusal("loaded static parent correspondence differs: " + name)
    stage = restart["stage"]
    if (baseline["parameters"] != {"Ca_in": stage["ca_in"], "Bo": stage["bond"]}
            or baseline["bc_cache_marker"] != stage["bc_mode"]
            or baseline["case"] != declaration["case"]
            or baseline["template"]["type"] != declaration["case"]["mesh"]["template"]
            or baseline["template"]["corner_refinement_active"] is not True
            or baseline["template"]["declared_corner_refinement_active"] is not True):
        raise PortExtractionRefusal("loaded forcing, case, BC marker or active q4 template differs")
    return {"static_current_arrays_layout_forcing_bc_time_case_q4": "verified",
            "parent_loaded_payload_equal": baseline["serialized_state"]["payload_sha256"] ==
                parent["serialized_state"]["payload_sha256"],
            "payload_comparison_role": "diagnostic only; no parent full-history/process equivalence gate",
            "parent_full_history_process_equivalence": "UNESTABLISHED NONCLAIM",
            "known_load_normalization_source": "a186 problem.py:9067,10345-10349 saves _run_statement_endtime but loads _loaded_run_statement_endtime"}


def _native_measure(problem, case):
    return {**corner._native_measures(problem, case), "frame_speed": _finite(problem.frame_speed())}


def _restore_loaded(problem, declaration, baseline, snapshot, exchange, anchors, result, check, observations):
    check()
    problem.load_state(io.BytesIO(snapshot), quiet=True,
                       additional_info={"exchange_msh_file": exchange})
    # Only observed loaded Python values are restored. Never assign the BC
    # marker, case, registry, native coefficients or an inferred producer flag.
    for name, value in baseline["python_flags"].items():
        setattr(problem, name, value)
    for index, state in enumerate(baseline["steppers"]):
        stepper = problem.time_stepper_pt(index)
        stepper.make_steady() if state["steady"] else stepper.undo_make_steady()
    check()
    values = _native_measure(problem, declaration["case"])
    _observe_scalars(observations, "after_restore", values)
    corner.qualification_measures(values, declaration["case"])
    if any(values[name] != declaration["producer_scalars"][name] for name in METRICS):
        raise PortExtractionRefusal("restored native scalars differ from the bound parent")
    if result is not None and any(values[name] != result["native_producer_integrals_before"][name]
                                  for name in RAW_MEASURES):
        raise PortExtractionRefusal("restored raw native integrals differ from the loaded parent")
    if loaded_baseline(problem, anchors=anchors)[0] != baseline:
        raise PortExtractionRefusal("full loaded state or exact registry member identity failed restoration")


def capture_owned_loaded(problem, declaration, owned, check, *, audit=None, observations=None):
    """Load owned bytes and verify the observed state, with anchored identities."""
    baseline = snapshot = exchange = result = anchors = None
    primary = None
    restoration = {"verified": False, "status": "baseline_unavailable"}
    container_changes = []
    try:
        check()
        problem.load_state(owned["state"]["path"], quiet=True,
                           additional_info={"exchange_msh_file": owned["mesh_exchange"]})
        if problem.is_distributed():
            raise PortExtractionRefusal("loaded distributed ownership cannot establish serial slot completeness")
        anchors = _IdentityAnchors(problem)
        baseline, snapshot, exchange = loaded_baseline(problem, anchors=anchors)
        correspondence = validate_static_parent(baseline, declaration)
        check()
        result = checked_loaded_capture(problem, declaration["case"], declaration["producer_scalars"],
            _native_measure, lambda value: loaded_baseline(value, anchors=anchors)[0],
            audit=audit, observations=observations)
        check()
    except BaseException as error:  # noqa: BLE001 - retain primary through cleanup and anchor release.
        primary = error
    finally:
        try:
            if isinstance(primary, (KeyboardInterrupt, SystemExit)):
                restoration = {"verified": False, "status": "skipped_after_interrupt"}
                primary.add_note("native restoration/assembly/snapshots skipped after interrupt; restoration unverified")
            elif baseline is not None:
                try:
                    _restore_loaded(problem, declaration, baseline, snapshot, exchange, anchors, result, check, observations)
                    restoration = {"verified": True, "status": "restored"}
                except BaseException as error:  # noqa: BLE001 - stop cleanup immediately on interrupt too.
                    restoration = {"verified": False, "status": "failed_or_not_admitted", "error": repr(error)}
                    if primary is None:
                        primary = error
                    else:
                        primary.add_note("loaded-state restoration unverified; native cleanup withheld: " + repr(error))
            elif primary is not None:
                primary.add_note("a complete post-load baseline was not captured; native restoration is unverified")
        finally:
            if primary is not None:
                _clear_completed_failure_frames(primary)
            if anchors is not None:
                container_changes = copy.deepcopy(anchors.container_changes)
                anchors.release()  # Drop every temporary native anchor BEFORE Problem context cleanup.
    if primary is not None:
        primary.port_restoration = restoration
        primary.port_container_changes = container_changes
        raise primary
    return {**result, "static_parent_correspondence": correspondence,
            "loaded_state_preservation": {"verified": True, "baseline": baseline,
            "restored": True, "snapshot_sha256": hashlib.sha256(snapshot).hexdigest(),
            "mesh_reference_normalization": "reference strings replaced only by exact mesh-content SHA256",
            "registry_container_changes": container_changes, "temporary_identity_anchors_released": True,
            "original_process_lifecycle_equivalence": "UNESTABLISHED NONCLAIM",
            "observed_load_flags": baseline["python_flags"]}}


def copy_owned_inputs(declaration, directory):
    """Copy exact admitted bytes; the source state and every mesh stay immutable."""
    runner.verify_restart_artifacts(declaration["restart"])
    directory.mkdir(mode=0o700)
    records, exchange = [], {}
    restart = declaration["restart"]
    for index, record in enumerate((restart["state"], *restart["meshes"])):
        source = runner._bound_file(record, Path("/"))
        destination = directory / ("state.dump" if index == 0 else f"mesh-{index:04d}.msh")
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(source.read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
        if runner.sha256_file(destination) != record["sha256"]:
            raise PortExtractionRefusal("owned input copy differs from bound parent bytes")
        copied = {"path": str(destination), "sha256": record["sha256"]}
        records.append(copied)
        if index:
            exchange[record["stored_path"]] = str(destination)
    runner.verify_restart_artifacts(restart)
    return {"state": records[0], "meshes": records[1:], "mesh_exchange": exchange}


def deadline_check(record, declaration, output):
    """Validate a separately hash-bound absolute deadline; select no budget here."""
    record = _absolute_record(record, "deadline")
    _, deadline = _bound(record)
    if (deadline.get("schema") != "herrada-static-port-deadline-v1"
            or deadline.get("exporter") != declaration["exporter"]
            or deadline.get("case") != declaration["case_record"]
            or deadline.get("packet") != declaration["packet"]
            or deadline.get("summary") != declaration["summary"]
            or deadline.get("component") != declaration["component"]
            or deadline.get("environment") != declaration["environment"]
            or deadline.get("output") != str(output)):
        raise PortExtractionRefusal("deadline does not bind this exact exporter, inputs and output")
    try:
        stop = datetime.fromisoformat(deadline["not_after_utc"])
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise PortExtractionRefusal("deadline requires an explicit UTC stop time") from error
    if stop.utcoffset() is None or stop.utcoffset().total_seconds() != 0 or datetime.now(UTC) >= stop:
        raise PortExtractionRefusal("separately bound deadline has expired or is not UTC")
    return deadline


@contextmanager
def preserving_context(context):
    """Keep the body failure primary even if context cleanup also fails."""
    value = context.__enter__()
    primary = None
    try:
        yield value
    except BaseException as error:  # noqa: BLE001 - defer rethrow until context cleanup is recorded.
        primary = error
    try:
        suppressed = context.__exit__(type(primary) if primary is not None else None,
                                      primary, primary.__traceback__ if primary is not None else None)
        if suppressed and primary is not None:
            primary.add_note("context attempted to suppress the primary failure; failure retained")
    except BaseException as cleanup:
        if primary is None:
            raise
        if cleanup is not primary:
            primary.add_note("context exit cleanup failed: " + repr(cleanup))
    if primary is not None:
        raise primary


@contextmanager
def native_session(declaration, runtime, audit):
    """Lazy future native boundary; class guards cover construction through exit."""
    nproc, problem_type = _native_runtime_api()
    # At this exact pin the non-MPI fallback reports zero; MPI COMM_WORLD
    # reports one for serial. Neither establishes a distributed contract.
    if type(nproc) is not int or nproc not in (0, 1):
        raise PortExtractionRefusal("static slot capture requires serial native enumeration")
    with deny_operations(problem_type, audit):
        problem = model.build_problem(declaration["case"], initial_bond=declaration["restart"]["stage"]["bond"])
        with preserving_context(problem):
            problem.set_output_directory(str(runtime))
            problem.set_linear_solver("superlu")
            problem.set_c_compiler("system")
            # a186 initialise() otherwise performs even a no-op _adapt(). A
            # projected initial condition can also solve before load. Neither
            # operation belongs to this static owned-copy lifecycle.
            problem.initial_adaption_steps = 0
            problem.project_initial_conditions = False
            problem.initialise()
            if problem.is_distributed():
                raise PortExtractionRefusal("distributed/ghost slot ownership has no established global enumeration contract")
            yield problem


def _native_runtime_api():
    from pyoomph.generic.mpi import get_mpi_nproc
    return get_mpi_nproc(), model._native_problem_types()[0]


def execute(declaration, output, deadline_record, *, session=None):
    """Publish no success until load, restoration, guards and context exit pass.

    Deadline checks are cooperative boundary checks. A caller must separately
    supervise the native process against that same deadline; no timer or process
    control is installed here. Failed output is retained as evidence. Unknown or
    native-created files are never recursively deleted.
    """
    output = runner.validate_output_path(Path(output), ROOT)
    audit, observations, owned, result = [], [], None, None
    def check():
        deadline_check(deadline_record, declaration, output)
        component, environment = runner.component_revision(), runner.pyoomph_revision()
        runner.require_clean_source(component)
        runner.require_pinned_environment(environment)
        if component != declaration["component"] or environment != declaration["environment"]:
            raise PortExtractionRefusal("live component or environment differs from exact admission")
        if _source_record(component) != declaration["exporter"]:
            raise PortExtractionRefusal("exporter source changed after admission")
        _bound(declaration["case_record"])
        _bound(declaration["summary"])
        runner.verify_restart_artifacts(declaration["restart"])
        if owned is not None:
            for record in (owned["state"], *owned["meshes"]):
                runner._bound_file(record, Path("/"))
    check()
    output.mkdir(mode=0o700)
    try:
        owned = copy_owned_inputs(declaration, output / "owned-inputs")
        runtime = output / "runtime"
        runtime.mkdir(mode=0o700)
        check()
        with (preserving_context((session or native_session)(declaration, runtime, audit)) as problem,
              deny_operations(problem, audit)):
            result = capture_owned_loaded(problem, declaration, owned, check, audit=audit, observations=observations)
        check()
        if result is None or audit:
            raise PortExtractionRefusal("native context suppressed an error or attempted a forbidden operation")
        receipt = {"schema": "herrada-static-port-capture-v1", "status": "static_capture_verified",
                   "admission": declaration, "deadline": deadline_record, "owned_inputs": owned,
                   "zero_operation_attempts": audit, "problem_context_exit_verified": True,
                   "cleanup": "contexts closed; owned input/runtime evidence retained; no recursive deletion",
                   "nonclaims": list(NONCLAIMS), "capture": result}
        _publish_capture(output / "capture.json", receipt)
        return receipt
    except BaseException as error:
        error.port_capture_attempted = True
        error.port_failure_path = str(output / "failure.json")
        failure = {"schema": "herrada-static-port-failure-v1", "status": "failed",
                   "primary_error": repr(error), "cleanup_errors": list(getattr(error, "__notes__", [])),
                   "restoration": getattr(error, "port_restoration", {"verified": False, "status": "not_reached"}),
                   "registry_container_changes": getattr(error, "port_container_changes", []),
                   "scalar_observations": observations,
                   "zero_operation_attempts": audit, "success_path_present": (output / "capture.json").exists(),
                   "cleanup": "owned output retained; unknown/native artifacts not deleted"}
        try:
            runner._exclusive_json(output / "failure.json", failure)
        except BaseException as cleanup:  # noqa: BLE001 - the original failure remains primary.
            error.add_note("failure receipt cleanup failed: " + repr(cleanup))
        raise


def _publish_capture(path, receipt):
    """Remove only our own incomplete success file if publication fails."""
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    identity = os.fstat(descriptor)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write((json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException as error:
        try:
            current = path.lstat()
            if (current.st_dev, current.st_ino) != (identity.st_dev, identity.st_ino):
                raise PortExtractionRefusal("incomplete capture ownership changed; cleanup withheld")
            path.unlink()
        except BaseException as cleanup:  # noqa: BLE001 - never delete an object whose identity changed.
            error.add_note("incomplete success publication cleanup failed: " + repr(cleanup))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--parent-sha256", required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--deadline", type=Path)
    parser.add_argument("--deadline-sha256")
    args = parser.parse_args(argv)
    try:
        declaration = admit(args.case, {"path": str(args.parent), "sha256": args.parent_sha256},
            {"path": str(args.summary), "sha256": args.summary_sha256}, args.out,
            component=runner.component_revision(), environment=runner.pyoomph_revision())
        if args.check:
            print(json.dumps({"status": "metadata_checked", "admission": declaration}, allow_nan=False))
            return 0
        if args.deadline is None or args.deadline_sha256 is None:
            raise PortExtractionRefusal("native execution disabled without a separately SHA-bound deadline")
        deadline_record = _absolute_record({"path": str(args.deadline), "sha256": args.deadline_sha256}, "deadline")
        deadline_check(deadline_record, declaration, runner.validate_output_path(args.out, ROOT))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    try:
        execute(declaration, args.out, deadline_record)
        return 0
    except BaseException as error:  # noqa: BLE001 - interrupted captures retain explicit CLI failure evidence.
        if not getattr(error, "port_capture_attempted", False):
            parser.error(str(error))
        print("capture failed: " + repr(error), file=sys.stderr)
        for note in getattr(error, "__notes__", []):
            print(note, file=sys.stderr)
        print("failure evidence: " + error.port_failure_path, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
