"""Separate final-target admission and prospective load/measure-only qualification.

Metadata checking consumes no native allowance. Execution requires a separately
bound root reservation and operational admission; no default grant is supplied.
The producer's summary and portable Bond packet remain immutable inputs.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from problems import paper_bubble as model
from runners import paper_corner_transition as corner
from runners import paper_same_bond_remesh as shared
from runners import run_paper_case as runner

SCHEMA = "herrada-final-state-qualification-v1"
DRIVER = "runners/paper_final_state_qualification.py"
CAPS = {"construct", "initialise", "load_state", "save_state", "snapshot", "restore",
        "get_residuals", "measure_calls", "signature_calls", "bc_preparation"}
# Necessary call-site lower bounds, not sufficient operational allowances.
# Loader: five snapshots, one restore, two loads, one residual assembly.
# Two extra signatures each save one snapshot; two measures each assemble once.
# BC minimum is stage-dependent: explicit preparation plus two load hooks for
# stationary/transient markers, versus preparation alone for init.
LIFECYCLE_MINIMA = {"construct": 1, "initialise": 1, "load_state": 2,
                    "save_state": 7, "snapshot": 7, "restore": 1,
                    "get_residuals": 3, "measure_calls": 2, "signature_calls": 2,
                    "bc_preparation": 1}
POLICY_KEYS = {"schema", "action_id", "source_commit", "driver_sha256", "pyoomph_commit",
               "native_core_sha256", "case", "packet", "summary", "parent_attempt_root",
               "attempt", "output", "output_identity", "not_after_utc"}
METRICS = ("stationary_residual_linf", "lower_pressure_rms", "lower_flux", "upper_flux",
           "gas_volume", "surface_volume", "frame_speed")

Refusal = shared.Refusal


def read_bound(record):
    """Reject duplicate keys, nonfinite numbers, aliases and stale content."""
    return shared.read_object(shared.bound(record))


def _equal_number(value, expected):
    return type(value) in (int, float) and math.isfinite(value) and value == expected


def validate_signature(signature):
    """Require complete finite fingerprints, not matching empty dictionaries."""
    if not isinstance(signature, dict):
        raise Refusal("state signature must be an object")
    arrays = signature.get("arrays")
    names = {"free_dofs", "positional_dof_mask", "pinned_values_with_positions",
             "interface_z", "interface_r"}
    if not isinstance(arrays, dict) or set(arrays) != names:
        raise Refusal("state signature lacks full fields, pins and interface fingerprints")
    def sha(value):
        return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    for value in arrays.values():
        if (not isinstance(value, dict) or not sha(value.get("sha256"))
                or not isinstance(value.get("dtype"), str) or not value["dtype"]
                or not isinstance(value.get("shape"), list)
                or any(type(n) is not int or n < 0 for n in value["shape"])):
            raise Refusal("malformed array fingerprint")
    serialized = signature.get("serialized_state")
    layout = signature.get("layout")
    if (not isinstance(serialized, dict) or not sha(serialized.get("payload_sha256"))
            or not sha(serialized.get("sha256"))
            or serialized.get("bc_cache_marker") != signature.get("bc_cache_marker")
            or signature.get("bc_cache_marker") not in {"init", "transient", "stationary"}
            or not isinstance(layout, dict) or layout.get("mode_setup") is not False
            or layout.get("base_mode") is not None or not sha(layout.get("dof_layout_sha256"))
            or type(layout.get("ndof")) is not int or layout["ndof"] <= 0
            or not isinstance(layout.get("dof_names"), list)
            or any(not isinstance(name, str) for name in layout["dof_names"])
            or not {"globals/U", "gas_volume/pressure"}.issubset(layout["dof_names"])):
        raise Refusal("malformed serialized history, BC or non-AZ layout fingerprint")
    for key in ("time", "volume", "frame_speed"):
        corner._finite(signature, key, positive=key == "volume")


def validate_final_summary(summary, case, restart):
    """Qualify only the explicit final schedule endpoint, never an intermediate."""
    model.validate_case(case)
    if not isinstance(summary, dict) or not isinstance(restart, dict):
        raise Refusal("final summary and restart must be objects")
    schedule = model.stationary_bond_schedule(case)
    last, target = len(schedule) - 1, case["physics"]["bond"]
    stage, phase = restart.get("stage"), summary.get("stationary_phase")
    if not isinstance(stage, dict) or not isinstance(phase, dict):
        raise Refusal("final qualification requires explicit stage and phase")
    checkpoint = phase.get("verified_checkpoint")
    if not isinstance(checkpoint, dict):
        raise Refusal("final qualification requires a verified checkpoint binding")
    if not isinstance(restart.get("state"), dict):
        raise Refusal("final state record must be an object")
    if (summary.get("status") != "completed"
            or summary.get("scientific_status") != "checks_passed"
            or summary.get("completion_reached") is not True
            or summary.get("phase_completion_reached") is not True
            or summary.get("azimuthal_stability") is not False
            or summary.get("problem") != "finite_gas_bubble"
            or case["physics"]["problem"] != "finite_gas_bubble"
            or restart.get("azimuthal_stability") is not False
            or stage.get("kind") != "completed_polish"
            or stage.get("bc_mode") not in {"init", "transient", "stationary"}
            or restart.get("state", {}).get("format") != "portable_file"
            or phase.get("case_target_reached") is not True):
        raise Refusal("requires a completed, all-checks-passed portable final target")
    for value in (stage.get("bond_index"), phase.get("stop_after_bond_index"),
                  checkpoint.get("bond_index")):
        if type(value) is not int or value != last:
            raise Refusal("final endpoint must be the computed last schedule index")
    for value in (stage.get("bond"), summary.get("bond"), phase.get("attained_bond"),
                  phase.get("case_target_bond"), checkpoint.get("bond")):
        if not _equal_number(value, target):
            raise Refusal("final Bond binding differs from the unchanged case target")
    for value in (stage.get("ca_in"), summary.get("ca_in")):
        if not _equal_number(value, case["physics"]["ca_in"]):
            raise Refusal("final capillary forcing differs from case")
    checks = summary.get("checks")
    if (not isinstance(checks, dict) or set(checks) != corner.CHECK_NAMES
            or any(value is not True for value in checks.values())):
        raise Refusal("requires exactly five literal True flags")
    runtime = Path(restart["parent_manifest"]["path"]).parent
    relative = f"checkpoints/bond_{last:03d}/resume.json"
    if (checkpoint.get("resume_packet") != relative
            or Path(restart["packet"]["path"]) != runtime / relative):
        raise Refusal("summary must bind the canonical final Bond resume packet")
    directory = (runtime / relative).parent
    if (Path(restart["state"]["path"]) != directory / "state.dump"
            or any(Path(mesh["path"]).parent != directory for mesh in restart.get("meshes", []))):
        raise Refusal("final packet must bind its own portable state and mesh directory")
    roundtrip = restart.get("roundtrip")
    if (not isinstance(roundtrip, dict) or roundtrip.get("verified") is not True
            or not isinstance(roundtrip.get("layout"), dict)
            or not isinstance(roundtrip.get("snapshot_restore"), dict)
            or not isinstance(roundtrip.get("bc_preparation"), dict)
            or roundtrip.get("snapshot_restore", {}).get("verified") is not True
            or roundtrip["snapshot_restore"].get("before") != roundtrip.get("after")
            or roundtrip["snapshot_restore"].get("after") != roundtrip.get("after")
            or roundtrip.get("bc_preparation", {}).get("verified") is not True):
        raise Refusal("final packet lacks completed portable roundtrip evidence")
    before, after = roundtrip.get("before"), roundtrip.get("after")
    validate_signature(before)
    validate_signature(after)
    def payload(signature):
        return {**signature, "serialized_state": {
            "payload_sha256": signature.get("serialized_state", {}).get("payload_sha256")}}
    if payload(before) != payload(after) or after.get("layout") != roundtrip["layout"]:
        raise Refusal("roundtrip changed fields, BC, layout or serialized history")
    preparation = roundtrip["bc_preparation"]
    validate_signature(preparation.get("before"))
    validate_signature(preparation.get("after"))
    def physical(signature):
        return {key: value for key, value in payload(signature).items() if key != "bc_cache_marker"}
    if physical(preparation["before"]) != physical(preparation["after"]):
        raise Refusal("BC preparation changed fields, pins or serialized history")
    if (after.get("parameters") != {"Ca_in": stage["ca_in"], "Bo": target}
            or after.get("bc_cache_marker") != stage["bc_mode"]):
        raise Refusal("roundtrip forcing or literal BC binding differs")
    result = corner.qualification_measures(summary, case)
    corner._finite(roundtrip, "stationary_residual_linf", nonnegative=True)
    if roundtrip["stationary_residual_linf"] > case["tolerances"]["newton"]:
        raise Refusal("roundtrip residual fails the original gate")
    for name in ("flux_absolute_error", "volume_relative_error"):
        if not math.isclose(corner._finite(summary, name, nonnegative=True),
                            result["measures"][name], rel_tol=1e-12, abs_tol=1e-15):
            raise Refusal("cached final measure disagrees with raw observables: " + name)
    return result


def verify_source(component):
    runner.require_clean_source(component)
    if runner.component_revision(ROOT) != component:
        raise Refusal("source revision changed")
    raw = (ROOT / DRIVER).read_bytes()
    if runner._git(ROOT, "show", f"{component['head']}:{DRIVER}") != raw:
        raise Refusal("final qualifier must be committed with these exact bytes")
    return hashlib.sha256(raw).hexdigest()


def tree_inventory(root):
    """Hash the entire parent attempt without following links or special files."""
    root = shared.canonical(str(root), directory=True)
    result = {}
    def walk_error(error):
        raise Refusal("parent attempt inventory failed: " + str(error)) from error
    for directory, directories, files in os.walk(root, followlinks=False, onerror=walk_error):
        for name in sorted(directories + files):
            path = Path(directory) / name
            if path.is_symlink():
                raise Refusal("parent attempt contains a symlink")
            if path.is_file():
                result[str(path.relative_to(root))] = {"sha256": runner.sha256_file(path),
                                                       "bytes": path.stat().st_size}
            elif path.is_dir():
                result[str(path.relative_to(root))] = {"directory": True}
            else:
                raise Refusal("parent attempt contains a special file")
    return result


def validate_attempt(policy, case, component, environment):
    """Bind the ordinary helper attempt without substituting case/out/runner."""
    attempt_path = shared.bound(policy["attempt"])
    attempt = shared.exact(shared.read_object(attempt_path),
                           {"schema", "attempt_id", "created_at", "manifest"}, "attempt")
    directory = attempt_path.parent
    if (attempt_path.name != "attempt.json" or directory.parent.name != "attempts"
            or directory.name != attempt["attempt_id"] or attempt["schema"] != "pyoomph-attempt-v1"):
        raise Refusal("requires an ordinary fresh attempt")
    # Reuse timestamp validation through the ordinary helper's actual contract.
    try:
        created = datetime.fromisoformat(attempt["created_at"])
    except (TypeError, ValueError) as error:
        raise Refusal("attempt creation timestamp is malformed") from error
    if created.utcoffset() is None or created.utcoffset().total_seconds() or created > datetime.now(UTC):
        raise Refusal("attempt creation time must be a past UTC instant")
    for name in ("base", "segments"):
        if any(shared.canonical(str(directory / name), directory=True).iterdir()):
            raise Refusal("attempt has existing history")
    launch = read_bound(attempt["manifest"])
    expected = {"schema": "pyoomph-run-manifest-v1", "case": policy["case"],
                "case_id": case["case_id"], "fem_commit": component["head"],
                "pyoomph_commit": policy["pyoomph_commit"],
                "core_sha256": policy["native_core_sha256"],
                "runner": {"path": str(ROOT / DRIVER), "sha256": policy["driver_sha256"]}}
    if any(launch.get(key) != value for key, value in expected.items()):
        raise Refusal("launch manifest differs from exact qualifier inputs")
    receipt = read_bound(launch.get("environment_receipt"))
    py = receipt.get("pyoomph", {})
    if not isinstance(py, dict) or not isinstance(receipt.get("interpreter"), dict):
        raise Refusal("environment pyoomph/interpreter records must be objects")
    if (receipt.get("schema") != "pyoomph-environment-v1" or receipt.get("compatible") is not True
            or py.get("resolved_commit") != model.PYOOMPH_COMMIT
            or py.get("locked_commit") != model.PYOOMPH_COMMIT
            or py.get("core_sha256") != policy["native_core_sha256"]
            or not environment.get("interpreter", {}).get("executable")
            or receipt.get("interpreter", {}).get("path") != environment["interpreter"]["executable"]):
        raise Refusal("attempt environment receipt differs")
    output = shared.canonical(policy["output"], exists=False)
    if output != directory / "runtime":
        raise Refusal("output must be the standard attempt runtime")
    identity = shared.exact(policy["output_identity"], {"mode", "parent", "directory"}, "output")
    if identity["parent"] != shared.directory_identity(directory):
        raise Refusal("attempt directory identity changed")
    if identity["mode"] == "absent":
        if output.exists() or identity["directory"] is not None:
            raise Refusal("output already exists")
    elif identity["mode"] == "precreated_empty":
        if (identity["directory"] != shared.directory_identity(output, timestamps=True)
                or any(output.iterdir())):
            raise Refusal("precreated runtime is occupied or changed")
    else:
        raise Refusal("unsupported output custody")
    return output


def admit(policy_record, *, component=None, environment=None):
    """Strict metadata-only declaration; this is never native qualification."""
    policy = shared.exact(read_bound(policy_record), POLICY_KEYS, "final policy")
    if policy["schema"] != SCHEMA:
        raise Refusal("unsupported final qualification policy")
    shared.identifier(policy["action_id"])
    shared.check_time(policy["not_after_utc"])
    component = runner.component_revision(ROOT) if component is None else component
    environment = runner.pyoomph_revision() if environment is None else environment
    own_hash = verify_source(component)
    runner.require_pinned_environment(environment)
    if (policy["source_commit"] != component["head"] or policy["driver_sha256"] != own_hash
            or policy["pyoomph_commit"] != model.PYOOMPH_COMMIT
            or environment["commit"] != model.PYOOMPH_COMMIT
            or policy["native_core_sha256"] != environment["native_core"]["sha256"]):
        raise Refusal("policy source/environment binding differs")
    case = model.read_case(shared.bound(policy["case"]))
    if (case["mesh"]["template"] != corner.CORNER_TEMPLATE
            or any(case["tolerances"][key] != value for key, value in shared.GATES.items())):
        raise Refusal("requires unchanged active Corner case and original gates")
    packet_path = shared.bound(policy["packet"])
    raw = shared.read_object(packet_path)
    meshes = raw.get("meshes")
    if not isinstance(meshes, list) or not meshes:
        raise Refusal("packet meshes must be a nonempty list")
    for record in (raw.get("parent_manifest"), raw.get("state"), *meshes):
        if not isinstance(record, dict):
            raise Refusal("packet artifact record must be an object")
        shared.bound({key: record.get(key) for key in ("path", "sha256")})
    restart = runner.validate_restart(packet_path, case, policy["case"]["sha256"],
        component=component, environment=environment, azimuthal_stability=False)
    parent = read_bound(restart["parent_manifest"])
    summary = read_bound(policy["summary"])
    runtime = Path(restart["parent_manifest"]["path"]).parent
    if shared.bound(policy["summary"]) != runtime / "summary.json":
        raise Refusal("summary must be canonical")
    lineage = parent.get("corner_lineage")
    if (not isinstance(lineage, dict) or lineage.get("schema") != corner.LINEAGE_SCHEMA
            or lineage.get("active") is not True
            or lineage.get("target_case_sha256") != policy["case"]["sha256"]
            or summary.get("corner_lineage") != lineage
            or summary.get("corner_refinement_active") is not True):
        raise Refusal("final state lacks exact active grading lineage")
    measures = validate_final_summary(summary, case, restart)
    producer_scalars = {name: corner._finite(
        restart["roundtrip"]["after"] if name == "frame_speed" and name not in summary else summary,
        name) for name in METRICS}
    attempt = shared.canonical(policy["parent_attempt_root"], directory=True)
    if runtime != attempt / "runtime":
        raise Refusal("parent attempt does not bind the producer runtime")
    output = validate_attempt(policy, case, component, environment)
    for path in (ROOT, attempt):
        if output.is_relative_to(path) or path.is_relative_to(output):
            raise Refusal("output overlaps source or the entire parent attempt")
    return {"schema": SCHEMA + "/checked", "policy_record": copy.deepcopy(policy_record),
            "policy": policy, "case": case, "restart": restart, "corner_lineage": lineage,
            "component": component, "environment": environment, "producer_measures": measures,
            "producer_scalars": producer_scalars,
            "parent_inventory": tree_inventory(attempt), "metadata_checked": True,
            "native_qualified": False}


def admission_for(record, declaration):
    """Root supplies a reserved finite allowance; this module never selects it."""
    admission = read_bound(record)
    shared.exact(admission, {"schema", "policy", "reservation", "not_after_utc"}, "admission")
    if admission["schema"] != SCHEMA + "/admission" or admission["policy"] != declaration["policy_record"]:
        raise Refusal("operational admission does not bind this policy")
    shared.check_time(admission["not_after_utc"])
    reservation = read_bound(admission["reservation"])
    shared.exact(reservation, {"schema", "policy", "whole_allowance_reserved", "caps",
                               "prior_expenditure", "historical_totals", "not_after_utc"}, "reservation")
    if (reservation["schema"] != SCHEMA + "/root-reservation"
            or reservation["policy"] != declaration["policy_record"]
            or reservation["whole_allowance_reserved"] is not True
            or not isinstance(reservation["prior_expenditure"], dict)
            or not isinstance(reservation["historical_totals"], dict)):
        raise Refusal("root reservation is absent or cross-bound")
    shared.check_time(reservation["not_after_utc"])
    caps = shared.exact(reservation["caps"], CAPS, "lifecycle caps")
    minima = {**LIFECYCLE_MINIMA, "bc_preparation": 1 + 2 * (
        declaration["restart"]["stage"]["bc_mode"] in {"stationary", "transient"})}
    if any(type(value) is not int or value < minima[key] for key, value in caps.items()):
        raise Refusal("finite lifecycle caps fall below necessary call-site minima")
    return admission, reservation


def claim_allowance(d, admission_record, admission, reservation):
    """Persist whole-allowance consumption outside the disposable runtime."""
    directory = Path(d["policy"]["attempt"]["path"]).parent
    path = directory / ("final-qualification-claim-" + d["policy"]["action_id"] + ".json")
    try:
        shared.exclusive(path, {"schema": SCHEMA + "/spent-claim", "whole_allowance_spent": True,
            "policy": d["policy_record"], "admission": admission_record,
            "reservation": admission["reservation"], "caps": reservation["caps"], "refunds": False})
    except FileExistsError as error:
        raise Refusal("final qualification allowance already claimed; replay refused") from error
    return {"path": str(path), "sha256": runner.sha256_file(path)}


class Budget:
    """Before-call accounting against the whole allowance already reserved by root."""

    def __init__(self, declaration, admission_record, output):
        self.d, self.record, self.output = declaration, admission_record, output
        self.used = dict.fromkeys(CAPS, 0)
        self.sequence = 0

    def debit(self, operation):
        shared.check_time(self.d["policy"]["not_after_utc"])
        _, reservation = admission_for(self.record, self.d)
        if operation not in CAPS or self.used[operation] >= reservation["caps"][operation]:
            raise Refusal("lifecycle allowance exhausted: " + operation)
        self.used[operation] += 1
        self.sequence += 1
        shared.exclusive(self.output / f"debit-{self.sequence:04d}.json",
                         {"operation": operation, "before_call": True, "used": self.used,
                          "refunds": False})


@contextmanager
def lifecycle_guards(problem_type, budget):
    """Class guards cover constructor, initialisation, loader and context cleanup."""
    from runners.extract_paper_port import deny_operations

    methods = {"initialise": "initialise", "load_state": "load_state", "save_state": "save_state",
               "get_residuals": "get_residuals", "_snapshot_state": "snapshot",
               "_restore_state": "restore", "actions_before_stationary_solve": "bc_preparation",
               "actions_before_transient_solve": "bc_preparation"}
    originals = {}
    try:
        with deny_operations(problem_type, []):
            for name, operation in methods.items():
                original = getattr(problem_type, name)
                originals[name] = (name in problem_type.__dict__, original)
                def guarded(self, *args, _original=original, _operation=operation, **kwargs):
                    budget.debit(_operation)
                    return _original(self, *args, **kwargs)
                setattr(problem_type, name, guarded)
            yield
    finally:
        for name, (owned, original) in originals.items():
            setattr(problem_type, name, original) if owned else delattr(problem_type, name)


class NativeBackend:
    """Exact existing loader; no same-Bond execute, polish or checkpoint calls."""

    @contextmanager
    def session(self, d, output, budget):
        from runners.extract_paper_port import _native_runtime_api, preserving_context

        budget.debit("construct")  # Includes lazy native API acquisition before construction.
        nproc, problem_type = _native_runtime_api()
        if type(nproc) is not int or nproc not in (0, 1):
            raise Refusal("cold final qualification requires a serial instance")
        with lifecycle_guards(problem_type, budget):
            problem = model.build_problem(d["case"], initial_bond=d["restart"]["stage"]["bond"])
            with preserving_context(problem):
                problem.set_output_directory(str(output / "solver"))
                problem.set_linear_solver("superlu")
                problem.set_c_compiler("system")
                problem.initial_adaption_steps = 0
                problem.project_initial_conditions = False
                problem.initialise()
                if problem.is_distributed():
                    raise Refusal("distributed final-state qualification is unsupported")
                yield problem

    def load(self, problem, d, output):
        from runners.extract_paper_port import copy_owned_inputs

        owned = copy_owned_inputs(d, output / "owned-inputs")
        restart = copy.deepcopy(d["restart"])
        restart["state"]["path"] = owned["state"]["path"]
        restart["meshes"] = [{**old, **new} for old, new in
                              zip(restart["meshes"], owned["meshes"], strict=True)]
        restart["mesh_exchange"] = owned["mesh_exchange"]
        model._load_stationary_restart(problem, d["case"], output, restart, False)

    def signature(self, problem, d):
        return model._stationary_state_signature(problem, False)

    def measures(self, problem, d):
        # Reuse the same forcing, free-multiplier and active-grading checks.
        class Uncharged:
            def debit(self, operation):
                if operation != "measure_calls":
                    raise Refusal("unexpected adapter operation")
        return shared.NativeBackend().measures((problem, {"budget": Uncharged()}), d)


def execute(declaration, admission_record, *, backend=None):
    """One fresh cold session; success is published only after context exit."""
    d = admit(declaration["policy_record"])
    if d != declaration:
        raise Refusal("checked declaration or entire parent attempt changed")
    admission, reservation = admission_for(admission_record, d)
    output = Path(d["policy"]["output"])
    manifest = {"schema": "pyoomph-runner-manifest-v1", "case_path": d["policy"]["case"]["path"],
                "created_at": datetime.now(UTC).isoformat(),
                "case_file": d["policy"]["case"]["path"], "case_sha256": d["policy"]["case"]["sha256"],
                "case_id": d["case"]["case_id"], "case_fields_used": list(model.CASE_FIELDS_USED),
                "units": "nondimensional (sigma=mu_liquid=R0=1)",
                "nondimensionalization": d["case"]["nondimensionalization"],
                "runner": {"path": str(ROOT / DRIVER), "sha256": d["policy"]["driver_sha256"]},
                "runner_path": str(ROOT / DRIVER), "runner_sha256": d["policy"]["driver_sha256"],
                "component": d["component"], "component_commit": d["component"]["commit"],
                "pyoomph": d["environment"], "argv": [sys.executable, str(ROOT / DRIVER),
                 d["policy"]["case"]["path"], "--out", str(output),
                 "--policy", d["policy_record"]["path"], "--policy-sha256", d["policy_record"]["sha256"],
                 "--admission", admission_record["path"], "--admission-sha256", admission_record["sha256"]],
                "azimuthal_stability": False,
                "qualification_policy": d["policy_record"], "admission": admission_record,
                "producer_restart": d["restart"], "producer_summary": d["policy"]["summary"]}
    claim = claim_allowance(d, admission_record, admission, reservation)
    budget = Budget(d, admission_record, output)
    backend = NativeBackend() if backend is None else backend
    try:
        shared.claim_output(output, d["policy"]["output_identity"], manifest)
        runner.append_progress(output, {"event": "final_cold_qualification_started"}, first=True)
        with backend.session(d, output, budget) as problem:
            # Input custody is checked again after native construction/initialisation.
            runner.verify_restart_artifacts(d["restart"])
            if tree_inventory(d["policy"]["parent_attempt_root"]) != d["parent_inventory"]:
                raise Refusal("parent attempt changed before cold load")
            backend.load(problem, d, output)
            budget.debit("signature_calls")
            before = backend.signature(problem, d)
            validate_signature(before)
            producer = d["restart"]["roundtrip"]["after"]
            for name in ("arrays", "parameters", "layout", "time", "volume", "frame_speed"):
                if before.get(name) != producer[name]:
                    raise Refusal("cold loaded state differs from the bound producer: " + name)
            if (before["serialized_state"]["payload_sha256"]
                    != producer["serialized_state"]["payload_sha256"]):
                raise Refusal("cold load changed bound serialized fields or history; no normalization waiver")
            measured = []
            for _ in range(2):
                budget.debit("measure_calls")
                values = backend.measures(problem, d)
                corner.qualification_measures(values, d["case"])
                if any(corner._finite(values, name) != d["producer_scalars"][name] for name in METRICS):
                    raise Refusal("cold measurements differ from bound producer scalars")
                measured.append(values)
            budget.debit("signature_calls")
            after = backend.signature(problem, d)
            validate_signature(after)
            if before != after or measured[0] != measured[1]:
                raise Refusal("cold measurement changed fields, pins, BC, layout or history")
        if tree_inventory(d["policy"]["parent_attempt_root"]) != d["parent_inventory"]:
            raise Refusal("producer attempt changed during qualification")
        read_bound(d["policy_record"])
        shared.check_time(d["policy"]["not_after_utc"])
        shared.bound(d["policy"]["case"])
        shared.bound(d["policy"]["attempt"])
        shared.bound(claim)
        read_bound(d["policy"]["summary"])
        runner.verify_restart_artifacts(d["restart"])
        admission_for(admission_record, d)
        verify_source(d["component"])
        if runner.pyoomph_revision() != d["environment"]:
            raise Refusal("environment changed during qualification")
        result = {"schema": SCHEMA + "/result", "native_qualified": True,
                  "qualification_policy": d["policy_record"], "admission": admission_record,
                  "producer_summary": d["policy"]["summary"], "producer_restart": d["restart"],
                  "parent_inventory": d["parent_inventory"], "before": before, "after": after,
                  "measurements": measured, "lifecycle_debits": budget.used,
                  "producer_scalar_agreement": dict.fromkeys(METRICS, True), "spent_claim": claim,
                  "reservation": admission["reservation"], "prior_expenditure": reservation["prior_expenditure"],
                  "historical_totals": reservation["historical_totals"],
                  "claim": "Fresh-instance final-target load/measure qualification only",
                  "original_process_equivalence": "UNESTABLISHED",
                  "paper_equivalence": "UNKNOWN"}
        shared.exclusive(output / "final-qualification.json", result)
    except BaseException as error:
        try:
            shared.exclusive(output / "qualification-failure.json",
                             {"native_qualified": False, "error": type(error).__name__ + ": " + str(error),
                              "lifecycle_debits": budget.used, "refunds": False,
                              "whole_allowance_spent": True, "spent_claim": claim})
        except BaseException as cleanup:  # noqa: BLE001 - preserve primary failure through receipt cleanup.
            error.add_note("failure receipt could not be written: " + repr(cleanup))
        raise
    return result


def _main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--admission-sha256")
    args = parser.parse_args(argv)
    if args.check and (args.admission is not None or args.admission_sha256 is not None):
        raise Refusal("--check cannot be combined with admission")
    d = admit({"path": str(args.policy), "sha256": args.policy_sha256})
    if (str(shared.canonical(str(args.case))) != d["policy"]["case"]["path"]
            or str(shared.canonical(str(args.out), exists=False)) != d["policy"]["output"]):
        raise Refusal("positional case and --out must be the real policy inputs")
    if args.check:
        print(json.dumps(d, sort_keys=True, allow_nan=False))
        return 0
    if args.admission is None or args.admission_sha256 is None:
        raise Refusal("native execution requires separately bound root admission")
    execute(d, {"path": str(args.admission), "sha256": args.admission_sha256})
    return 0


def main(argv=None):
    try:
        return _main(argv)
    except (ValueError, OSError, TypeError, KeyError, AttributeError) as error:
        print("final qualification refused: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
