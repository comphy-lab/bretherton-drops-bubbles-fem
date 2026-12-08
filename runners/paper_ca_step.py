"""Typed final-parent consumption and one prospective fixed-Bond Ca step.

All admission is metadata only. Root provenance is evidence, not a signature
or an attestation. A prospective native adapter supplies no numerical grant.
The unchanged stationary loader and final predicate also validate Ca children
under their own case; the original corner target is never relabelled.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import struct
import sys
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import CodeType

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from problems import paper_bubble as model
from runners import paper_corner_transition as corner
from runners import paper_final_state_qualification as final
from runners import paper_same_bond_remesh as shared
from runners import run_paper_case as runner

SCHEMA = "herrada-current-ca-step-v1"
DRIVER = "runners/paper_ca_step.py"
Refusal = shared.Refusal
METRICS = final.METRICS
SOURCE_CAPS = {"callbacks_per_mesh": 40, "callbacks_total": 160,
               "completed_remeshes": 3, "inversion_retries": 3}
PARENT_BOND = 1.56  # This interface's accepted fixed-Bond comparison anchor.
SOURCE_KEYS = {"source_commit", "driver_sha256", "pyoomph_commit", "native_core_sha256"}
PARENT_KEYS = {"schema", "kind", "case", "packet", "summary", "qualification",
               "strict_consumption"}
PATH_KEYS = {"schema", "path_id", "root", "direction", "values", "cases", "action_ids",
             "source_caps", "not_after_utc", *SOURCE_KEYS}
POLICY_KEYS = {"schema", "action_id", "path", "index", "parent", "case", "attempt",
               "output", "output_identity", "budget", "not_after_utc", *SOURCE_KEYS}
QUALIFIER_RESULT_KEYS = {
    "schema", "native_qualified", "qualification_policy", "admission", "producer_summary",
    "producer_restart", "parent_inventory", "before", "after", "measurements",
    "lifecycle_debits", "producer_scalar_agreement", "spent_claim", "reservation",
    "prior_expenditure", "historical_totals", "claim", "original_process_equivalence",
    "paper_equivalence"}
# Fixed no-remesh success-path witness, from the unchanged helper definitions:
# signature sites in execute=7; parent snapshot=1; assignment=4;
# two loaders=10; polish=1; checkpoint=6; six load fingerprints=12.
# Each snapshot calls save_state; checkpoint also saves directly. Remeshing
# enabled in the case adds the core's pre-Newton snapshot/save. These are
# necessary wrapper floors, never universal sufficiency or native actuals.
SNAPSHOT_WITNESS = {"execute_signatures": 7, "parent_snapshot": 1,
    "assignment": 4, "two_loaders": 10, "polish": 1,
    "checkpoint": 6, "six_load_fingerprints": 12}
LIFECYCLE_MINIMA = {"construct": 2, "initialise": 2, "load_state": 6,
                    "save_state": sum(SNAPSHOT_WITNESS.values()) + 1,
                    "snapshot": sum(SNAPSHOT_WITNESS.values()), "restore": 3,
                    "get_residuals": 10, "measure_calls": 4, "checkpoint_calls": 1,
                    "native_solve_entries": 2, "newton_allowance": 1,
                    "remesh_attempts": 0}


def lifecycle_minima(case):
    extra = int(case["mesh"]["remeshing"])
    return {**LIFECYCLE_MINIMA, "snapshot": LIFECYCLE_MINIMA["snapshot"] + extra,
        "save_state": LIFECYCLE_MINIMA["save_state"] + extra,
        "newton_allowance": min(40, case["solve"]["max_newton_iterations"])}


def read_bound(record):
    return shared.read_object(shared.bound(record))


def file_record(path):
    return {"path": str(path), "sha256": shared.digest(path)}


def artifact(record):
    if not isinstance(record, dict):
        raise Refusal("artifact must be an object")
    return shared.bound({key: record.get(key) for key in ("path", "sha256")})


def verify_source(component):
    runner.require_clean_source(component)
    if runner.component_revision(ROOT) != component:
        raise Refusal("source revision changed")
    raw = (ROOT / DRIVER).read_bytes()
    if runner._git(ROOT, "show", f"{component['head']}:{DRIVER}") != raw:
        raise Refusal("Ca driver must be committed with these exact bytes")
    return hashlib.sha256(raw).hexdigest()


def source_guards(component=None, environment=None):
    component = runner.component_revision(ROOT) if component is None else component
    environment = runner.pyoomph_revision() if environment is None else environment
    # Apply these here, even when the caller supplies cached records or replaces
    # the driver-byte probe in a software test.
    runner.require_clean_source(component)
    runner.require_pinned_environment(environment)
    own_hash = verify_source(component)
    return component, environment, own_hash


def bind_source(value, component, environment, own_hash):
    expected = {"source_commit": component["head"], "driver_sha256": own_hash,
                "pyoomph_commit": model.PYOOMPH_COMMIT,
                "native_core_sha256": environment["native_core"]["sha256"]}
    if any(value.get(key) != item for key, item in expected.items()):
        raise Refusal("current source/environment binding differs")


def validate_child_case(parent, child):
    model.validate_case(parent)
    model.validate_case(child)
    expected = copy.deepcopy(parent)
    expected["case_id"] = child["case_id"]
    expected["physics"]["ca_in"] = child["physics"]["ca_in"]
    if child != expected or child["case_id"] == parent["case_id"]:
        raise Refusal("only ca_in and a distinct case_id may change in the whole case")


def qualifier_source(policy, component, environment):
    """The consumed policy used the unchanged current reviewed qualifier bytes."""
    raw = (ROOT / final.DRIVER).read_bytes()
    if (policy["driver_sha256"] != hashlib.sha256(raw).hexdigest()
            or runner._git(ROOT, "show", f"{policy['source_commit']}:{final.DRIVER}") != raw
            or runner._git(ROOT, "merge-base", "--is-ancestor", policy["source_commit"],
                           component["head"]) is None
            or policy["pyoomph_commit"] != model.PYOOMPH_COMMIT
            or policy["native_core_sha256"] != environment["native_core"]["sha256"]):
        raise Refusal("qualification source/driver/environment differs from current reviewed helper")


def strict_consumption(record, subject, result):
    """Validate a future root record against direct files and State exports.

    ``success_receipt`` is the complete parsed CLI stdout, not a success flag.
    State inputs are a simulation object, its released reservation, and a
    root-normalized strict-release action record. The direct release CLI emits
    RELEASED and SOURCE_COMMIT, not an action JSON or simulation hash. Root
    must retain and bind that stdout and released history/checksum evidence in
    its normalized record. These are provenance assertions, not a raw State
    API response or cryptographic attestation; no checkpoint is required here.
    """
    value = shared.exact(read_bound(record), {"schema", "subject", "native_exit", "cli_exit",
        "output", "success_receipt", "archive_manifest", "state_release",
        "state_reservation", "state_simulation"}, "root strict consumption")
    if value["schema"] != SCHEMA + "/root-strict-consumption" or value["subject"] != subject:
        raise Refusal("strict consumption subject differs")
    for key in ("native_exit", "cli_exit"):
        receipt = shared.exact(read_bound(value[key]),
            {"schema", "subject", "role", "exit_code", "direct", "completed"}, "direct exit")
        if (receipt["schema"] != SCHEMA + "/direct-exit" or receipt["subject"] != subject
                or receipt["role"] != key.removesuffix("_exit")
                or type(receipt["exit_code"]) is not int or receipt["exit_code"] != 0
                or receipt["direct"] is not True or receipt["completed"] is not True):
            raise Refusal("direct native AND CLI exit 0 are required")
    output = shared.exact(value["output"], {"path", "precreated_empty", "exclusive_owned_writer",
        "identity_before", "identity_after"}, "strict output custody")
    directory = shared.canonical(output["path"], directory=True)
    if (output["precreated_empty"] is not True or output["exclusive_owned_writer"] is not True
            or output["identity_before"] != output["identity_after"]
            or output["identity_after"] != shared.directory_identity(directory)
            or Path(subject["qualification"]["path"]).parent != directory):
        raise Refusal("strict output must retain its exclusive owned precreated identity")
    if any((directory / name).exists() or (directory / name).is_symlink()
           for name in ("qualification-failure.json", "ca-step-failure.json")):
        raise Refusal("failure file contradicts success")
    if read_bound(value["success_receipt"]) != result:
        raise Refusal("complete parsed success receipt differs from result")
    archive = shared.exact(read_bound(value["archive_manifest"]),
        {"schema", "subject", "complete", "archive", "artifacts", "custody"}, "archive manifest")
    if (archive["schema"] != SCHEMA + "/archive" or archive["subject"] != subject
            or archive["complete"] is not True):
        raise Refusal("archive manifest is incomplete or cross-bound")
    shared.bound(archive["archive"])
    if not isinstance(archive["artifacts"], list) or not archive["artifacts"]:
        raise Refusal("archive must inventory bound artifacts")
    records = []
    for item in archive["artifacts"]:
        item = shared.exact(item, {"file", "bytes"}, "archive artifact")
        path = shared.bound(item["file"])
        if type(item["bytes"]) is not int or item["bytes"] != path.stat().st_size:
            raise Refusal("archive artifact size differs")
        records.append(item["file"])
    if len({item["path"] for item in records}) != len(records):
        raise Refusal("duplicate archive artifact")
    restart = result.get("producer_restart", {})
    dependencies = [*subject.values(), value["native_exit"], value["cli_exit"], value["success_receipt"],
                    restart.get("parent_manifest"), restart.get("state"), *restart.get("meshes", [])]
    dependencies.extend(result[key] for key in ("qualification_policy", "admission", "reservation",
        "spent_claim", "execution_policy", "execution_admission", "permanent_claim", "whole_path_claim")
        if key in result)
    if any({key: item.get(key) for key in ("path", "sha256")} not in records
           for item in dependencies if isinstance(item, dict)):
        raise Refusal("archive omits a consumed subject artifact")
    reservation = read_bound(value["state_reservation"])
    simulation = read_bound(value["state_simulation"])
    release = read_bound(value["state_release"])
    action = release.get("release_action", release)
    evidence = shared.exact(release.get("source_evidence"),
        {"cli_stdout", "released_history", "archive_checksum"}, "root-normalized release evidence")
    stdout = shared.bound(evidence["cli_stdout"]).read_text().splitlines()
    history = read_bound(evidence["released_history"])
    history_reservation = history.get("reservation", history)
    checksum = shared.bound(evidence["archive_checksum"]).read_text().split()
    commits = [line.removeprefix("SOURCE_COMMIT ") for line in stdout if line.startswith("SOURCE_COMMIT ")]
    if (history_reservation != reservation or f"RELEASED {reservation.get('id')}" not in stdout
            or len(commits) != 1 or len(commits[0]) != 40
            or any(c not in "0123456789abcdef" for c in commits[0])
            or not checksum or checksum[0] != archive["archive"]["sha256"]):
        raise Refusal("root-normalized release differs from direct CLI/history/checksum evidence")
    closeout = reservation.get("closeout_evidence", {})
    if not isinstance(closeout, dict) or not isinstance(release.get("release_action", release), dict):
        raise Refusal("malformed root-normalized strict-release record")
    custody = closeout.get("custody", {})
    if not isinstance(custody, dict) or not isinstance(simulation.get("data_locations"), list):
        raise Refusal("malformed State archive custody")
    simulation_hash = hashlib.sha256(json.dumps(simulation, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    run_root = shared.canonical(simulation.get("run_path"), directory=True)
    if (action.get("decision") != "release" or action.get("stage") != "verified"
            or action.get("simulation_sha256") != simulation_hash
            or reservation.get("state") != "released"
            or closeout.get("reservation_id") != reservation.get("id")
            or action.get("reservation_generation") != closeout.get("generation_sha256")
            or not isinstance(action.get("reservation_generation"), str)
            or closeout.get("simulation_id") != simulation.get("id")
            or simulation.get("reservation_id") != reservation.get("id")
            or simulation.get("status") != "post_processed"
            or closeout.get("simulation_status") != "post_processed"
            or closeout.get("live", {}).get("status") != "idle"
            or not directory.is_relative_to(run_root)
            or custody != archive["custody"] or custody.get("state") != "verified"
            or custody.get("custody") != "primary_archive"
            or not any(isinstance(location, dict)
                and all(location.get(key) == item for key, item in custody.items())
                for location in simulation.get("data_locations", []))):
        raise Refusal("actual State strict-release/archive bindings differ")
    return value


def validate_measurement_proof(result, restart, summary, case, *, ordinary):
    if result.get("native_qualified") is not True or result.get("producer_restart") != restart:
        raise Refusal("qualification must bind the exact validated producer restart")
    before, after = result.get("before"), result.get("after")
    final.validate_signature(before)
    final.validate_signature(after)
    if before != after:
        raise Refusal("qualification changed its full signature")
    producer = restart["roundtrip"]["after"]
    for key in ("arrays", "parameters", "layout", "time", "volume", "frame_speed"):
        if after.get(key) != producer.get(key):
            raise Refusal("qualification differs from producer signature: " + key)
    if (after["serialized_state"]["payload_sha256"]
            != producer["serialized_state"]["payload_sha256"]):
        raise Refusal("qualification differs from producer serialized payload")
    if after["bc_cache_marker"] != restart["stage"]["bc_mode"]:
        raise Refusal("qualification literal BC marker differs")
    measurements = result.get("measurements")
    if (not isinstance(measurements, list) or len(measurements) != 2
            or measurements[0] != measurements[1]):
        raise Refusal("qualification requires two identical complete measurements")
    agreement = shared.exact(result.get("producer_scalar_agreement"), METRICS,
                             "exact seven-metric agreement")
    if any(value is not True for value in agreement.values()):
        raise Refusal("producer scalar agreement requires literal True")
    scalars = {name: corner._finite(producer if name == "frame_speed" and name not in summary
                                   else summary, name) for name in METRICS}
    for values in measurements:
        corner.qualification_measures(values, case)
        if any(corner._finite(values, name) != scalars[name] for name in METRICS):
            raise Refusal("qualification scalar differs from producer")
    if not ordinary:
        cold = shared.exact(result.get("cold_session"), {"before", "after", "measurements"}, "cold child proof")
        if (cold["before"] != before or cold["after"] != after
                or cold["measurements"] != measurements[1]):
            raise Refusal("cold child proof differs from actual signature/measurement pair")
        corner.qualification_measures(result.get("pre_checkpoint_measures"), case)
    if ordinary:
        shared.exact(result, QUALIFIER_RESULT_KEYS, "complete current qualifier result")
        if result["schema"] != final.SCHEMA + "/result":
            raise Refusal("wrong current qualifier result schema")
        policy = read_bound(result["qualification_policy"])
        shared.exact(policy, final.POLICY_KEYS, "producer qualification policy")
        if (policy["schema"] != final.SCHEMA or policy["packet"] != restart["packet"]
                or policy["summary"] != result["producer_summary"]
                or policy["case"]["sha256"] != restart["case_sha256"]
                or policy["output_identity"].get("mode") != "precreated_empty"):
            raise Refusal("qualifier policy does not bind this precreated terminal parent")
        admission = read_bound(result["admission"])
        reservation = read_bound(result["reservation"])
        claim = read_bound(result["spent_claim"])
        if (admission.get("policy") != result["qualification_policy"]
                or admission.get("reservation") != result["reservation"]
                or reservation.get("policy") != result["qualification_policy"]
                or reservation.get("whole_allowance_reserved") is not True
                or claim.get("policy") != result["qualification_policy"]
                or claim.get("admission") != result["admission"]
                or claim.get("reservation") != result["reservation"]
                or claim.get("whole_allowance_spent") is not True
                or claim.get("refunds") is not False
                or result["prior_expenditure"] != reservation.get("prior_expenditure")
                or result["historical_totals"] != reservation.get("historical_totals")):
            raise Refusal("qualifier reservation/admission/permanent spent claim differs")
        caps = shared.exact(reservation.get("caps"), final.CAPS, "qualifier lifecycle caps")
        used = shared.exact(result["lifecycle_debits"], final.CAPS, "qualifier lifecycle debits")
        minima = {**final.LIFECYCLE_MINIMA, "bc_preparation": 1 + 2 * (
            restart["stage"]["bc_mode"] in {"stationary", "transient"})}
        if any(type(caps[key]) is not int or type(used[key]) is not int
               or not minima[key] <= used[key] <= caps[key] for key in final.CAPS):
            raise Refusal("qualifier lifecycle debit/cap differs")
        inventory = final.tree_inventory(policy["parent_attempt_root"])
        if inventory != result["parent_inventory"]:
            raise Refusal("whole producer attempt changed after qualification")
    return scalars


def validate_path(record, root, component, environment, own_hash):
    path = shared.exact(read_bound(record), PATH_KEYS, "predeclared Ca path")
    shared.identifier(path["path_id"])
    shared.check_time(path["not_after_utc"])
    bind_source(path, component, environment, own_hash)
    values, cases, actions = path["values"], path["cases"], path["action_ids"]
    if (path["schema"] != SCHEMA + "/path" or path["root"] != root["parent_record"]
            or root["parent"]["kind"] != "ordinary_final"
            or path["source_caps"] != SOURCE_CAPS
            or not isinstance(values, list) or not 1 <= len(values) <= 8
            or not isinstance(cases, list) or len(cases) != len(values)
            or not isinstance(actions, list) or len(actions) != len(values)
            or len(set(actions)) != len(actions) or path["path_id"] in actions
            or path["direction"] not in {"increasing", "decreasing"}):
        raise Refusal("path must bind its root and at most eight fixed steps/source caps")
    previous = root["case"]["physics"]["ca_in"]
    case_ids = {root["case"]["case_id"]}
    for number, case_record, action_id in zip(values, cases, actions, strict=True):
        shared.identifier(action_id)
        corner._finite({"ca_in": number}, "ca_in")
        if not (number > previous if path["direction"] == "increasing" else number < previous):
            raise Refusal("Ca path must be strictly monotone without insertion or retargeting")
        child = read_bound(case_record)
        validate_child_case(root["case"], child)
        if child["physics"]["ca_in"] != number or child["case_id"] in case_ids:
            raise Refusal("path case/forcing or distinct child identity differs")
        case_ids.add(child["case_id"])
        previous = number
    return path


def ca_lineage(path_record, path, index, parent_record):
    return {"schema": SCHEMA + "/lineage", "path": path_record, "root": path["root"],
            "parent": parent_record, "index": index, "case": path["cases"][index],
            "ca_in": path["values"][index], "source_caps": SOURCE_CAPS}


def admit_parent(record, *, component=None, environment=None, _seen=()):
    """Consume an immutable typed terminal parent, without native imports/work."""
    component, environment, own_hash = source_guards(component, environment)
    parent = shared.exact(read_bound(record), PARENT_KEYS, "typed terminal parent")
    if record["path"] in _seen or len(_seen) > 8:
        raise Refusal("cyclic or overlong Ca parent chain")
    seen = (*_seen, record["path"])
    if parent["schema"] != SCHEMA + "/parent" or parent["kind"] not in {"ordinary_final", "ca_child"}:
        raise Refusal("unsupported typed parent")
    case = read_bound(parent["case"])
    model.validate_case(case)
    if (case["physics"]["problem"] != "finite_gas_bubble"
            or case["physics"]["bond"] != PARENT_BOND
            or case["mesh"]["template"] != corner.CORNER_TEMPLATE
            or any(case["tolerances"][key] != value for key, value in shared.GATES.items())):
        raise Refusal("requires the Bo1.56 finite-gas target, active Corner template and original gates")
    raw = read_bound(parent["packet"])
    if not isinstance(raw.get("meshes"), list) or not raw["meshes"]:
        raise Refusal("parent must bind every portable mesh")
    for item in (raw.get("parent_manifest"), raw.get("state"), *raw["meshes"]):
        artifact(item)
    restart = runner.validate_restart(shared.bound(parent["packet"]), case,
        parent["case"]["sha256"], component=component, environment=environment,
        azimuthal_stability=False)
    manifest = read_bound(restart["parent_manifest"])
    runtime = Path(restart["parent_manifest"]["path"]).parent
    if shared.bound(parent["summary"]) != runtime / "summary.json":
        raise Refusal("parent summary must be canonical")
    if any((runtime / name).exists() or (runtime / name).is_symlink()
           for name in ("qualification-failure.json", "ca-step-failure.json")):
        raise Refusal("failed/contradictory parent publication")
    summary = read_bound(parent["summary"])
    final.validate_final_summary(summary, case, restart)
    lineage = manifest.get("corner_lineage")
    if (not isinstance(lineage, dict) or lineage.get("schema") != corner.LINEAGE_SCHEMA
            or lineage.get("active") is not True or summary.get("corner_lineage") != lineage
            or summary.get("corner_refinement_active") is not True):
        raise Refusal("parent requires unchanged active corner lineage")
    result = read_bound(parent["qualification"])
    ordinary = parent["kind"] == "ordinary_final"
    root = None
    previous = None
    index = -1
    if ordinary:
        if lineage.get("target_case_sha256") != parent["case"]["sha256"]:
            raise Refusal("ordinary final root was relabelled")
        if (result.get("producer_summary") != parent["summary"]
                or Path(parent["qualification"]["path"]).name != "final-qualification.json"):
            raise Refusal("wrong producer summary or final qualification path")
    else:
        ca = summary.get("ca_lineage")
        if not isinstance(ca, dict) or manifest.get("ca_lineage") != ca:
            raise Refusal("typed child lacks separate exact Ca lineage")
        previous = admit_parent(ca.get("parent"), component=component, environment=environment,
                                _seen=seen)
        root = previous if previous["parent"]["kind"] == "ordinary_final" else previous["root"]
        path = validate_path(ca.get("path"), root, component, environment, own_hash)
        index = ca.get("index")
        if (type(index) is not int or not 0 <= index < len(path["values"])
                or index != previous["index"] + 1
                or (index == 0 and ca["parent"] != path["root"])
                or (index > 0 and (previous["summary"]["ca_lineage"]["path"] != ca["path"]
                    or previous["parent"]["case"] != path["cases"][index - 1]))
                or ca != ca_lineage(ca["path"], path, index, ca["parent"])
                or parent["case"] != path["cases"][index]
                or lineage != root["corner_lineage"]
                or result != summary or parent["qualification"] != parent["summary"]
                or summary.get("schema") != SCHEMA + "/result"):
            raise Refusal("Ca child is not the immediate predeclared own-case successor")
        validate_child_case(previous["case"], case)
        execution_policy = read_bound(summary.get("execution_policy"))
        if (manifest.get("ca_step_policy") != summary["execution_policy"]
                or execution_policy.get("parent") != ca["parent"]
                or execution_policy.get("case") != parent["case"]
                or execution_policy.get("path") != ca["path"]
                or execution_policy.get("index") != index):
            raise Refusal("typed child execution policy differs from lineage")
        claim = read_bound(summary.get("permanent_claim"))
        whole = read_bound(summary.get("whole_path_claim"))
        if (claim.get("schema") != shared.SCHEMA + "/claim"
                or whole.get("schema") != shared.SCHEMA + "/claim"
                or claim.get("policy") != summary["execution_policy"]
                or claim.get("path") != ca["path"] or whole.get("path") != ca["path"]
                or claim.get("grant") != execution_policy.get("budget")
                or whole.get("grant") != execution_policy.get("budget")
                or claim.get("action_id") != path["action_ids"][index]
                or claim.get("index") != index
                or any(item.get("refunds") is not False or item.get("actual_updates") is not None
                       or item.get("actual_update_status") != "UNOBSERVED" for item in (claim, whole))):
            raise Refusal("typed child lacks matching permanent whole-path/step claims")
    scalars = validate_measurement_proof(result, restart, summary, case, ordinary=ordinary)
    subject = {key: parent[key] for key in ("case", "packet", "summary", "qualification")}
    strict = strict_consumption(parent["strict_consumption"], subject, result)
    if ordinary:
        qualification_policy = read_bound(result["qualification_policy"])
        qualifier_source(qualification_policy, component, environment)
        identity = qualification_policy["output_identity"].get("directory")
        if (qualification_policy["case"] != parent["case"]
                or qualification_policy["parent_attempt_root"] != str(runtime.parent)
                or qualification_policy["output"] != strict["output"]["path"]
                or not isinstance(identity, dict)
                or {key: identity.get(key) for key in ("device", "inode", "uid", "mode")}
                    != strict["output"]["identity_before"]):
            raise Refusal("strict custody differs from the actual qualification policy")
    else:
        identity = execution_policy["output_identity"]["directory"]
        if (execution_policy["output"] != str(runtime)
                or execution_policy["output"] != strict["output"]["path"]
                or {key: identity.get(key) for key in ("device", "inode", "uid", "mode")}
                    != strict["output"]["identity_before"]):
            raise Refusal("strict child custody differs from execution policy")
    return {"parent_record": copy.deepcopy(record), "parent": parent, "case": case,
            "restart": restart, "summary": summary, "qualification": result,
            "strict_consumption": strict, "corner_lineage": lineage, "root": root,
            "index": index, "previous": previous, "producer_scalars": scalars, "signature": result["after"],
            "parent_inventory": final.tree_inventory(runtime.parent),
            "metadata_checked": True, "native_authorised": False}


def validate_attempt(policy, case, component, environment):
    """Use the ordinary attempt layout, binding this distinct driver exactly."""
    attempt_path = shared.bound(policy["attempt"])
    attempt = shared.exact(read_bound(policy["attempt"]),
        {"schema", "attempt_id", "created_at", "manifest"}, "ordinary attempt")
    directory = attempt_path.parent
    if (attempt["schema"] != "pyoomph-attempt-v1" or attempt_path.name != "attempt.json"
            or directory.parent.name != "attempts" or directory.name != attempt["attempt_id"]):
        raise Refusal("requires a fresh ordinary attempt")
    try:
        created = datetime.fromisoformat(attempt["created_at"])
    except (ValueError, TypeError) as error:
        raise Refusal("invalid attempt timestamp") from error
    if created.utcoffset() is None or created.utcoffset().total_seconds() or created > datetime.now(UTC):
        raise Refusal("attempt creation must be a past UTC instant")
    for name in ("base", "segments"):
        if any(shared.canonical(str(directory / name), directory=True).iterdir()):
            raise Refusal("attempt already has history")
    launch = read_bound(attempt["manifest"])
    expected = {"schema": "pyoomph-run-manifest-v1", "case": policy["case"],
        "case_id": case["case_id"], "fem_commit": component["head"],
        "pyoomph_commit": model.PYOOMPH_COMMIT, "core_sha256": policy["native_core_sha256"],
        "runner": {"path": str(ROOT / DRIVER), "sha256": policy["driver_sha256"]}}
    if any(launch.get(key) != value for key, value in expected.items()):
        raise Refusal("attempt manifest differs from real case/source/environment/driver")
    receipt = read_bound(launch.get("environment_receipt"))
    py, interpreter = receipt.get("pyoomph"), receipt.get("interpreter")
    if (not isinstance(py, dict) or not isinstance(interpreter, dict)
            or receipt.get("schema") != "pyoomph-environment-v1"
            or receipt.get("compatible") is not True
            or py.get("resolved_commit") != model.PYOOMPH_COMMIT
            or py.get("locked_commit") != model.PYOOMPH_COMMIT
            or py.get("core_sha256") != policy["native_core_sha256"]
            or not environment.get("interpreter", {}).get("executable")
            or interpreter.get("path") != environment["interpreter"]["executable"]):
        raise Refusal("attempt environment receipt differs")
    output = shared.canonical(policy["output"], directory=True)
    identity = shared.exact(policy["output_identity"], {"mode", "parent", "directory"}, "output")
    if (output != directory / "runtime" or identity["mode"] != "precreated_empty"
            or identity["parent"] != shared.directory_identity(directory)
            or identity["directory"] != shared.directory_identity(output, timestamps=True)
            or any(output.iterdir())):
        raise Refusal("requires this exclusive owned precreated empty runtime and unchanged identity")
    return output


def grant_for(policy, path):
    """A caller supplies every step allowance; reserve the entire path at entry."""
    grant = shared.exact(read_bound(policy["budget"]), shared.GRANT_KEYS, "whole future grant")
    if (grant["schema"] != SCHEMA + "/budget" or grant["action_id"] != path["path_id"]
            or grant["scope"] != {"path": policy["path"], **{key: policy[key] for key in SOURCE_KEYS}}):
        raise Refusal("whole future grant differs from immutable path/source")
    shared.identifier(grant["grant_id"])
    # Reserve room in the existing v2 identifier namespace for per-step slots.
    if len(grant["grant_id"]) > 60:
        raise Refusal("grant identifier leaves no room for permanent step claims")
    shared.check_time(grant["not_after_utc"])
    allowances = grant["remaining_new_allowances"]
    if not isinstance(allowances, list) or len(allowances) != len(path["values"]):
        raise Refusal("whole future finite allowances must be explicit before step one")
    for caps, case_record in zip(allowances, path["cases"], strict=True):
        shared.exact(caps, shared.CAPS, "step lifecycle allowances")
        minima = lifecycle_minima(read_bound(case_record))
        if any(type(value) is not int or value < minima[key]
               for key, value in caps.items()):
            raise Refusal("finite allowances fall below necessary wrapper call minima")
        if caps["checkpoint_calls"] != 1:
            raise Refusal("one portable checkpoint sequence per step")
    prior, totals = grant["prior_expenditure"], grant["historical_totals"]
    if not isinstance(prior, list) or not prior:
        raise Refusal("immutable prior expenditure is required")
    for item in prior:
        shared.bound(item)
    shared.exact(totals, {"scope", "campaign_total_known", "actual_updates", "remesh_attempts"},
                 "historical totals")
    if not isinstance(totals["scope"], str) or not totals["scope"] or type(totals["campaign_total_known"]) is not bool:
        raise Refusal("historical scope/known status is required")
    for key in ("actual_updates", "remesh_attempts"):
        number = totals[key]
        if ((number is not None and (type(number) is not int or number < 0))
                or (totals["campaign_total_known"] and number is None)):
            raise Refusal("historical actual totals are unknown or nonnegative, never invented")
    authority = shared.exact(read_bound(grant["ledger_authority"]),
        {"schema", "campaign_id", "ledger_root", "prior_expenditure", "historical_totals"},
        "v2 permanent ledger authority")
    if (authority["schema"] != shared.SCHEMA + "/ledger"
            or not isinstance(authority["campaign_id"], str) or not authority["campaign_id"]
            or authority["prior_expenditure"] != prior or authority["historical_totals"] != totals):
        raise Refusal("permanent ledger history differs")
    ledger = shared.canonical(authority["ledger_root"], directory=True)
    for name in ("actions", "grants", "events"):
        shared.canonical(str(ledger / name), directory=True)
    shared.canonical(str(ledger / "lock"))
    return grant, authority


def prepare_step(record, *, component=None, environment=None):
    component, environment, own_hash = source_guards(component, environment)
    policy = shared.exact(read_bound(record), POLICY_KEYS, "one-step policy")
    if policy["schema"] != SCHEMA:
        raise Refusal("wrong Ca step policy schema")
    shared.check_time(policy["not_after_utc"])
    bind_source(policy, component, environment, own_hash)
    parent = admit_parent(policy["parent"], component=component, environment=environment)
    root = parent if parent["parent"]["kind"] == "ordinary_final" else parent["root"]
    path = validate_path(policy["path"], root, component, environment, own_hash)
    index = policy["index"]
    if (type(index) is not int or not 0 <= index < len(path["values"])
            or index != parent["index"] + 1
            or (index > 0 and parent["summary"]["ca_lineage"]["path"] != policy["path"])
            or policy["case"] != path["cases"][index]
            or policy["action_id"] != path["action_ids"][index]):
        raise Refusal("step must use the immediate predecessor and predeclared index/case/path")
    child = read_bound(policy["case"])
    validate_child_case(parent["case"], child)
    output = validate_attempt(policy, child, component, environment)
    for forbidden in (ROOT, Path(parent["restart"]["parent_manifest"]["path"]).parent.parent,
                      Path(parent["parent"]["qualification"]["path"]).parent):
        if output.is_relative_to(forbidden) or forbidden.is_relative_to(output):
            raise Refusal("output overlaps source or immutable parent custody")
    grant, authority = grant_for(policy, path)
    ledger = Path(authority["ledger_root"])
    forbidden = [ROOT, output]
    ancestor = parent
    while ancestor is not None:
        forbidden.extend((Path(ancestor["restart"]["parent_manifest"]["path"]).parent.parent,
                          Path(ancestor["parent"]["qualification"]["path"]).parent.parent))
        ancestor = ancestor["previous"]
    if any(ledger.is_relative_to(tree) or tree.is_relative_to(ledger) for tree in forbidden):
        raise Refusal("permanent ledger overlaps source/output/immutable ancestor custody")
    declaration = {"schema": SCHEMA + "/checked", "policy_record": copy.deepcopy(record),
        "policy": policy, "path": path, "parent": parent, "case": child,
        "component": component, "environment": environment, "grant": grant,
        "ledger_authority": authority, "corner_lineage": root["corner_lineage"],
        "ca_lineage": ca_lineage(policy["path"], path, index, policy["parent"]),
        "metadata_checked": True, "native_authorised": False}
    ledger_precheck(declaration)
    return declaration


def whole_claim(d):
    grant = d["grant"]
    return {"schema": shared.SCHEMA + "/claim", "action_id": d["path"]["path_id"],
        "grant_id": grant["grant_id"], "path": d["policy"]["path"], "grant": d["policy"]["budget"],
        "whole_new_allowance_reserved": grant["remaining_new_allowances"],
        "prior_expenditure": grant["prior_expenditure"], "historical_totals": grant["historical_totals"],
        "refunds": False, "actual_updates": None, "actual_update_status": "UNOBSERVED"}


def ledger_precheck(d):
    """Read only, repeated under the ledger lock before *any* new output/claim."""
    ledger = Path(d["ledger_authority"]["ledger_root"])
    whole = whole_claim(d)
    index, grant_id = d["policy"]["index"], d["grant"]["grant_id"]
    if index == 0:
        shared.ensure_unused(ledger, d["path"]["path_id"], grant_id)
    else:
        for directory, identity in (("grants", grant_id), ("actions", d["path"]["path_id"])):
            if read_bound(file_record(ledger / directory / (identity + ".json"))) != whole:
                raise Refusal("whole future allowance ownership differs")
    ancestors = {}
    previous = d["parent"]
    while previous is not None:
        ancestors[previous["index"]] = previous
        previous = previous["previous"]
    for number, action_id in enumerate(d["path"]["action_ids"]):
        step_id = grant_id + f".step-{number}"
        if number >= index:
            shared.ensure_unused(ledger, action_id, step_id)
        else:
            expected = {**whole, "action_id": action_id, "grant_id": step_id,
                "whole_path_grant_id": grant_id, "index": number,
                "policy": ancestors[number]["summary"]["execution_policy"]}
            for directory, identity in (("grants", step_id), ("actions", action_id)):
                if read_bound(file_record(ledger / directory / (identity + ".json"))) != expected:
                    raise Refusal("prior path claim ownership differs")
            shared.canonical(str(ledger / "events" / action_id), directory=True)


class Budget(shared.Budget):
    """Compatible v2 claims/debits; the whole path is irrevocably reserved."""

    def __init__(self, declaration):
        self.original = declaration
        selected = {**declaration, "grant": {**declaration["grant"],
            "remaining_new_allowances": declaration["grant"]["remaining_new_allowances"][
                declaration["policy"]["index"]]}}
        super().__init__(selected)

    def claim(self, before_claim=None):
        d = self.original
        grant, authority = grant_for(d["policy"], d["path"])
        if grant != d["grant"] or authority != d["ledger_authority"]:
            raise Refusal("whole future allowance binding changed")
        ledger = Path(authority["ledger_root"])
        fd = os.open(ledger / "lock", os.O_RDWR | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            ledger_precheck(d)
            if before_claim is not None:
                before_claim()
            path_id, grant_id = d["path"]["path_id"], grant["grant_id"]
            slot = ledger / "grants" / (grant_id + ".json")
            whole = whole_claim(d)
            if d["policy"]["index"] == 0:
                self.reservation_state = "UNKNOWN"
                shared.exclusive(slot, whole)  # First durable write consumes every future allowance.
                self.reservation_state = "RESERVED"
                shared.exclusive(ledger / "actions" / (path_id + ".json"), whole)
            elif read_bound(file_record(slot)) != whole:
                raise Refusal("whole future allowance was not reserved by step one")
            index = d["policy"]["index"]
            if index:
                previous = ledger / "actions" / (d["path"]["action_ids"][index - 1] + ".json")
                previous_claim = shared.read_object(shared.canonical(str(previous)))
                if (previous_claim.get("path") != d["policy"]["path"]
                        or previous_claim.get("index") != index - 1):
                    raise Refusal("immediate predecessor has no matching permanent claim")
            step_id = grant_id + f".step-{index}"
            action_id = d["policy"]["action_id"]
            claim = {**whole, "action_id": action_id, "grant_id": step_id,
                "whole_path_grant_id": grant_id, "index": index, "policy": d["policy_record"]}
            self.reservation_state = "RESERVED"
            shared.exclusive(ledger / "grants" / (step_id + ".json"), claim)
            shared.exclusive(ledger / "actions" / (action_id + ".json"), claim)
            self.events = ledger / "events" / action_id
            self.events.mkdir(mode=0o700)
            self.claimed = True
        finally:
            os.close(fd)

    def debit(self, operation, units=1):
        shared.check_time(self.original["path"]["not_after_utc"])
        super().debit(operation, units)


LIFECYCLE_CALLS = {"initialise": "initialise", "load_state": "load_state",
    "save_state": "save_state", "get_residuals": "get_residuals",
    "_snapshot_state": "snapshot", "_restore_state": "restore"}
CALLBACKS = {"actions_before_newton_solve", "actions_after_newton_step",
             "actions_after_newton_solve", "actions_before_remeshing"}


def guarded_names():
    from runners.extract_paper_port import OPERATIONS
    # Instance callback interception through the C++ virtual trampoline is not
    # established. Leave callbacks to the exact source-owned Budget hook.
    return ((set(OPERATIONS) | set(LIFECYCLE_CALLS)) - CALLBACKS) | {"actions_before_stationary_solve"}


class NativeGuard:
    """Pinned Python entry contract, with anchored registries and sticky denials.

    a186 solve -> steady_newton_solve(0) is charged before every native entry,
    including inversion retries. The component Budget hook owns callback caps.
    Mesh replacement is allowed only inside native load/remesh calls; equation
    trees, registered template handles and existing inversion members survive.
    These guards do not claim visibility of arbitrary C++ internal calls.
    """

    def __init__(self, problem, budget, *, initialised=True, signature=None):
        self.p, self.budget, self.signature = problem, budget, signature
        self.phase = {"polish": False, "denied": [], "solve_calls": 0,
            "completed_remeshes": 0, "stationary_entry_wrappers": 0,
            "owned_hook_additions": [], "mesh_transitions": [], "bc_transitions": []}
        self.mode = "observe"
        self.depth = {name: 0 for name in ("solve", "steady_newton_solve", "force_remesh", "mesh")}
        self.capturing = False
        self.closed = False
        self.mesh_invalid = False
        self.owner = None
        self.hook = None
        helper = model.polish_confined_state
        self.helper = helper
        code = next((c for c in helper.__code__.co_consts if isinstance(c, CodeType) and c.co_name == "Budget"), None)
        self.hook_codes = {} if code is None else {
            c.co_name: c for c in code.co_consts if isinstance(c, CodeType)}
        if initialised:
            self.anchor()

    def deny(self, name):
        self.phase["denied"].append(name)
        raise Refusal("forbidden native operation: " + name)

    def meshes(self):
        p = self.p
        result = {}
        for name, mesh in getattr(p, "_meshdict", {}).items():
            if mesh.get_problem() is not p or mesh.get_full_name() != name:
                self.deny("mesh ownership/name")
            result[name] = (mesh, mesh.get_eqtree(), type(mesh), getattr(mesh, "_templatemesh", None))
        for mesh in getattr(p, "_interfacemeshes", ()):
            name = mesh.get_full_name()
            if name in result or mesh.get_problem() is not p:
                self.deny("interface ownership/name")
            result[name] = (mesh, mesh.get_eqtree(), type(mesh), None)
        return result

    def anchor(self):
        from runners.extract_paper_port import REGISTRIES
        p = self.p
        self.owner = {name: (getattr(p, name, None), tuple(getattr(p, name, ()) or ()))
                      for name in REGISTRIES}
        self.handles = tuple(getattr(p, "_meshtemplate_list", ()))
        self.templates = tuple(handle._get_template() for handle in self.handles)
        self.remeshers = tuple(handle.remesher for handle in self.handles)
        self.eqsystem = getattr(p, "_equation_system", None)
        self.paper_handle = getattr(p, "_paper_mesh_template", None)
        self.mesh_owner = self.meshes()

    def owned_hook(self, hook):
        cls = type(hook)
        if not self.hook_codes or cls.__module__ != self.helper.__module__ or cls.__qualname__ != self.helper.__qualname__ + ".<locals>.Budget":
            return False
        for name, code in self.hook_codes.items():
            method = getattr(cls, name, None)
            if getattr(method, "__code__", None) is not code:
                return False
            cells = dict(zip(method.__code__.co_freevars, method.__closure__ or (), strict=True))
            if "problem" in cells and cells["problem"].cell_contents is not self.p:
                return False
        if set(vars(hook)) & set(self.hook_codes):
            return False
        if {name for name, value in vars(cls).items() if callable(value)} != set(self.hook_codes):
            return False
        if hasattr(hook, "_problem") and hook._problem is not self.p:
            return False
        return not any(type(getattr(hook, name, None)) is not int or not 0 <= getattr(hook, name) <= limit
                       for name, limit in (("updates", 160), ("stage_updates", 40), ("remeshes", 3)))

    def check(self, *, final_check=False):
        if self.closed or self.owner is None:
            return
        p = self.p
        if self.mesh_invalid:
            self.deny("mesh ownership unverified after failed transition")
        hooks, prefix = self.owner["_hooks"]
        current = getattr(p, "_hooks", None)
        if current is not hooks or len(current) not in (len(prefix), len(prefix) + 1) or any(
                item is not old for item, old in zip(current, prefix)):
            self.deny("hook registry mutation")
        if len(current) == len(prefix) + 1:
            added = current[-1]
            if self.hook is None:
                if not self.phase["polish"] or not self.owned_hook(added):
                    self.deny("foreign polish hook")
                self.hook = added
                self.phase["owned_hook_additions"].append({"class": type(added).__qualname__,
                    "prefix_length": len(prefix), "retained": True})
            if added is not self.hook or not self.owned_hook(added):
                self.deny("polish hook identity/method mutation")
            if (final_check or not self.phase["polish"]) and added.active is not False:
                self.deny("polish hook left active")
        elif self.hook is not None:
            self.deny("owned polish hook removed")
        for name in ("_meshtemplate_list", "_domains_remesh_on_inversion", "_meshdict"):
            original, members = self.owner[name]
            value = getattr(p, name, None)
            if value is not original:
                self.deny("registry container mutation: " + name)
            if name == "_meshtemplate_list" and (len(value or ()) != len(members) or any(
                    item is not old for item, old in zip(value or (), members, strict=True))):
                self.deny("template handle registry mutation")
            if name == "_domains_remesh_on_inversion" and any(old not in value for old in members):
                self.deny("inversion registry member removed")
        if getattr(p, "_equation_system", None) is not self.eqsystem:
            self.deny("BC equation ownership mutation")
        if getattr(p, "_paper_mesh_template", None) is not self.paper_handle:
            self.deny("paper template handle changed")
        for handle, remesher in zip(self.handles, self.remeshers, strict=True):
            template = handle._get_template()
            if (type(template) is not type(handle) or template.remesher is not remesher
                    or template.get_problem() is not p
                    or template.corner_refinement_active is not True
                    or handle.corner_refinement_active is not True):
                self.deny("BC template/remesher/grading ownership")
        if self.depth["mesh"]:
            return  # Only mesh members are in flight; hard anchors above are still checked.
        if any(handle._get_template() is not template for handle, template in
               zip(self.handles, self.templates, strict=True)):
            self.deny("effective BC template changed outside lifecycle")
        interfaces, members = self.owner["_interfacemeshes"]
        live_interfaces = getattr(p, "_interfacemeshes", None)
        if live_interfaces is not interfaces or tuple(live_interfaces or ()) != members:
            self.deny("interface registry changed outside lifecycle")
        current_meshes = self.meshes()
        if set(current_meshes) != set(self.mesh_owner):
            self.deny("mesh domain/interface names changed")
        for name, record in current_meshes.items():
            old = self.mesh_owner[name]
            if record[:3] != old[:3] or record[3] is not old[3]:
                self.deny("mesh registry mutation outside load/remesh")
        inv, old_inv = self.owner["_domains_remesh_on_inversion"]
        if inv is not None and set(inv) != set(old_inv):
            self.deny("inversion registry mutation outside load/remesh")

    def fingerprint(self):
        if self.signature is None or self.capturing:
            return None
        self.capturing = True
        try:
            return self.signature(self.p)
        finally:
            self.capturing = False

    @contextmanager
    def mesh_change(self, operation):
        before = self.fingerprint()
        old = self.mesh_owner
        old_inv = self.owner["_domains_remesh_on_inversion"][1]
        self.depth["mesh"] += 1
        primary = None
        try:
            yield
        except BaseException as error:  # noqa: BLE001 - preserve the original through ownership refresh.
            primary = error
        try:
            self.check()
            current = self.meshes()
            if set(current) != set(old) or any(record[1:3] != old[name][1:3]
                                               for name, record in current.items()):
                self.deny("load/remesh changed semantic mesh/BC layout")
            templates = {item[3] for item in current.values() if item[3] is not None}
            if any(type(template) not in {type(handle) for handle in self.handles}
                   or template.remesher not in self.remeshers or template.get_problem() is not self.p
                   or template.corner_refinement_active is not True for template in templates):
                self.deny("foreign replacement template")
            inv = getattr(self.p, "_domains_remesh_on_inversion", None)
            if inv is not None and (not set(old_inv).issubset(inv) or not set(inv).issubset(set(old_inv) | templates)):
                self.deny("foreign inversion registry addition")
            self.mesh_owner = current
            self.owner["_domains_remesh_on_inversion"] = (inv, tuple(inv or ()))
            interfaces = getattr(self.p, "_interfacemeshes", None)
            self.owner["_interfacemeshes"] = (interfaces, tuple(interfaces or ()))
            self.templates = tuple(handle._get_template() for handle in self.handles)
        except BaseException as refresh:
            self.mesh_invalid = True
            if primary is None:
                raise
            primary.add_note("failed transition ownership refresh unverified: " + repr(refresh))
        finally:
            self.depth["mesh"] -= 1
        if primary is not None:
            self.phase["mesh_transitions"].append({"operation": operation, "before": before,
                "after": None, "status": "failed", "ownership_refreshed": not self.mesh_invalid,
                "error": repr(primary)})
            raise primary
        after = self.fingerprint()
        if before is not None and after is not None:
            if before["layout"]["dof_names"] != after["layout"]["dof_names"]:
                self.deny("replacement changed DOF names")
            if operation == "force_remesh" and any(before[key] != after[key] for key in ("parameters", "time")):
                self.deny("remesh changed forcing/time")
        self.phase["mesh_transitions"].append({"operation": operation, "before": before,
            "after": after, "names": sorted(current), "inversion_members_retained": len(old_inv)})

    @contextmanager
    def scope(self, mode):
        self.check()
        old = self.mode
        self.mode = mode
        try:
            yield
        finally:
            self.mode = old

    def call(self, name, original, args, kwargs):
        self.check()
        p, depth, phase = self.p, self.depth, self.phase
        if name == "actions_before_stationary_solve":
            if self.mode not in {"load", "restore", "assign", "checkpoint", "initialise"} and not phase["polish"]:
                self.deny("undeclared native BC preparation")
            before = p._last_bc_setting
            result = original(*args, **kwargs)
            after = p._last_bc_setting
            if after not in {before, "stationary"}:
                self.deny("unsupported native BC marker transition")
            phase["bc_marker"] = after
            phase["bc_transitions"].append({"before": before, "after": after, "mode": self.mode})
            self.check()
            return result
        if name in LIFECYCLE_CALLS:
            if name == "initialise" and self.mode != "initialise":
                self.deny("undeclared initialisation")
            if name in {"load_state", "_restore_state"} and self.mode not in {"load", "restore", "checkpoint"} and not phase["polish"]:
                self.deny("undeclared native load/restore")
            self.budget.debit(LIFECYCLE_CALLS[name])
            if name == "load_state" and not depth["mesh"]:
                with self.mesh_change(name):
                    return original(*args, **kwargs)
            result = original(*args, **kwargs)
            if name == "initialise":
                self.anchor()
            self.check()
            return result
        if name == "solve":
            iterations = kwargs.get("max_newton_iterations")
            if (not phase["polish"] or depth["solve"] or args
                    or kwargs.get("timestep") is not None or kwargs.get("spatial_adapt", 0) != 0
                    or kwargs.get("do_not_set_IC") is not True
                    or type(iterations) is not int or not 0 < iterations <= 40):
                self.deny("undeclared/nonstationary solve")
            phase["solve_calls"] += 1
            self.budget.debit("native_solve_entries")  # Legacy budget key counts wrapper entries.
        elif name == "steady_newton_solve":
            if not phase["polish"] or depth["solve"] != 1 or depth[name] or kwargs or args not in ((), (0,)):
                self.deny("undeclared steady_newton_solve")
            iterations = p.max_newton_iterations
            if type(iterations) is not int or not 0 < iterations <= 40:
                self.deny("unbounded native Newton allowance")
            self.budget.debit("native_solve_entries")
            self.budget.debit("newton_allowance", iterations)
            phase["stationary_entry_wrappers"] += 1
            self.entry_allowance = iterations
            self.entry_callbacks = 0
        elif name == "force_remesh":
            if not phase["polish"] or depth["solve"] != 1 or depth["steady_newton_solve"] or depth[name] or phase["completed_remeshes"] >= 3:
                self.deny("undeclared/exhausted remesh")
            if kwargs.get("num_adapt", 0) != 0 or getattr(p, "max_refinement_level", 0) != 0:
                self.deny("adaptive remesh")
            self.budget.debit("remesh_attempts")
        else:
            self.deny(name)
        depth[name] += 1
        try:
            if name == "force_remesh":
                with self.mesh_change(name):
                    result = original(*args, **kwargs)
                if result is True:
                    phase["completed_remeshes"] += 1
            else:
                result = original(*args, **kwargs)
            self.check()
            return result
        finally:
            depth[name] -= 1

    def close(self):
        try:
            self.check(final_check=True)
            if self.phase["denied"]:
                raise Refusal("native guard denial remains sticky")
        finally:
            # Native release destroys meshes before unloading their code. Drop all
            # temporary strong mesh/template references before that native cleanup.
            self.owner = self.mesh_owner = self.handles = self.templates = self.remeshers = self.hook = self.eqsystem = self.paper_handle = None
            self.closed = True
            self.mode = "cleanup"


@contextmanager
def native_guards(problem, budget):
    """Instance form for software seams; production also covers construction/exit."""
    guard = NativeGuard(problem, budget)
    guard.phase["_guard"] = guard
    originals = {}
    try:
        for name in guarded_names():
            if hasattr(problem, name):
                original = getattr(problem, name)
                originals[name] = (name in vars(problem), original)
                def wrapped(*args, _name=name, _original=original, **kwargs):
                    return guard.call(_name, _original, args, kwargs)
                setattr(problem, name, wrapped)
        yield guard.phase
        guard.close()
    finally:
        for name, (local, original) in originals.items():
            setattr(problem, name, original) if local else delattr(problem, name)


@contextmanager
def native_class_guards(problem_type):
    """Deny constructor/foreign-instance work; dispatch only the owned lifecycle."""
    active, originals = [None], {}
    try:
        for name in guarded_names():
            if hasattr(problem_type, name):
                original = getattr(problem_type, name)
                originals[name] = (name in vars(problem_type), original)
                def wrapped(problem, *args, _name=name, _original=original, **kwargs):
                    guard = active[0]
                    if guard is None or guard.p is not problem:
                        raise Refusal("native entry outside owned session: " + _name)
                    return guard.call(_name, _original.__get__(problem, type(problem)), args, kwargs)
                setattr(problem_type, name, wrapped)
        yield active
    finally:
        for name, (local, original) in originals.items():
            setattr(problem_type, name, original) if local else delattr(problem_type, name)


class NativeBackend:
    """Prospective pinned adapter; actual readiness requires future admission."""

    def require_supported(self):
        if model.PYOOMPH_COMMIT != "a186e07e1a7ea6b74ecc4f3a3fc39cc763d41618":
            raise Refusal("native adapter pin differs")
        for name in ("_load_stationary_restart", "_prepare_stationary_bc_state",
                     "_checkpoint_stationary_state", "polish_confined_state"):
            if not callable(getattr(model, name, None)):
                raise Refusal("native helper unavailable: " + name)

    def dependencies(self):
        from runners.extract_paper_port import _native_runtime_api, preserving_context
        return _native_runtime_api(), preserving_context

    @contextmanager
    def session(self, d, output, budget):
        budget.debit("construct")
        (nproc, problem_type), preserving_context = self.dependencies()
        if type(nproc) is not int or nproc not in (0, 1):
            raise Refusal("Ca adapter requires a serial fresh session")
        with native_class_guards(problem_type) as active:
            parent = d["parent"]
            problem = model.build_problem(parent["case"], initial_bond=parent["restart"]["stage"]["bond"])
            guard = NativeGuard(problem, budget, initialised=False, signature=self.signature)
            active[0] = guard
            self._guard = guard
            try:
                with preserving_context(problem) as entered:
                    if entered is not problem:
                        raise Refusal("foreign native context instance")
                    try:
                        with guard.scope("initialise"):
                            problem.set_output_directory(str(output / "solver"))
                            problem.set_linear_solver("superlu")
                            problem.set_c_compiler("system")
                            problem.initial_adaption_steps = 0
                            problem.project_initial_conditions = False
                            problem.max_refinement_level = 0
                            problem.initialise()
                        if problem.is_distributed():
                            raise Refusal("distributed Ca ownership is unsupported")
                        self.verify_runtime(problem, parent["case"])
                        yield problem
                    finally:
                        primary = sys.exc_info()[1]
                        try:
                            guard.close()
                        except BaseException as error:
                            if primary is None:
                                raise
                            primary.add_note("native guard close failed: " + repr(error))
            finally:
                self._guard = None
                active[0] = None

    @contextmanager
    def guards(self, problem, budget):
        guard = getattr(self, "_guard", None)
        if guard is not None:
            if guard.p is not problem:
                raise Refusal("foreign guarded problem")
            yield guard.phase
            guard.check(final_check=True)
            if guard.phase["denied"]:
                raise Refusal("native guard denial remains sticky")
        else:
            with native_guards(problem, budget) as phase:
                self._guard = phase["_guard"]
                try:
                    yield phase
                finally:
                    self._guard = None

    @contextmanager
    def operation(self, mode):
        guard = getattr(self, "_guard", None)
        if guard is None:
            yield
        else:
            with guard.scope(mode):
                yield

    def load(self, problem, d, output):
        from runners.extract_paper_port import copy_owned_inputs

        parent = d["parent"]
        owned = copy_owned_inputs({"restart": parent["restart"]}, output / "owned-inputs")
        restart = copy.deepcopy(parent["restart"])
        restart["state"]["path"] = owned["state"]["path"]
        restart["meshes"] = [{**old, **new} for old, new in
                             zip(restart["meshes"], owned["meshes"], strict=True)]
        restart["mesh_exchange"] = owned["mesh_exchange"]
        with self.operation("load"):
            model._load_stationary_restart(problem, parent["case"], output, restart, False)
        guard = getattr(self, "_guard", None)
        if guard is not None:
            guard.check()
            guard.anchor()  # Frozen registry identity starts at the qualified loaded parent.

    def signature(self, problem):
        return model._stationary_state_signature(problem, False)

    def verify_runtime(self, problem, case):
        if (problem.case != case
                or problem._paper_mesh_template._get_template().corner_refinement_active is not True
                or problem._paper_mesh_template.corner_refinement_active is not True
                or getattr(problem, "_corner_transition_active", False) is not False
                or problem.is_normal_mode_stability_set_up() is not False
                or problem.get_bifurcation_tracking_mode() != ""):
            raise Refusal("native case/grading/non-AZ/tracking differs")

    def snapshot(self, problem):
        flags = {name: getattr(problem, name) for name in (
            "_first_step", "_taken_already_an_unsteady_step", "_last_step_was_stationary")}
        steady = tuple(problem.time_stepper_pt(i).is_steady() for i in range(problem.ntime_stepper()))
        eigen = problem.eigen_data_in_states
        try:
            problem.eigen_data_in_states = True
            native = problem._snapshot_state()
        finally:
            problem.eigen_data_in_states = eigen
        # Python ownership metadata accompanies the native stream in memory;
        # it is not a replacement serialization of native fields or history.
        return {"native": native, "case": copy.deepcopy(problem.case),
                "flags": flags, "steady": steady, "eigen_data_in_states": eigen}

    def restore(self, problem, snapshot):
        problem.case = copy.deepcopy(snapshot["case"])
        with self.operation("restore"):
            try:
                problem._restore_state(snapshot["native"])
            finally:
                for name, value in snapshot["flags"].items():
                    setattr(problem, name, value)
                problem.eigen_data_in_states = snapshot["eigen_data_in_states"]
                if problem.ntime_stepper() != len(snapshot["steady"]):
                    raise Refusal("rollback stepper count changed")
                for index, state in enumerate(snapshot["steady"]):
                    stepper = problem.time_stepper_pt(index)
                    stepper.make_steady() if state else stepper.undo_make_steady()
            problem._domains_to_remesh.clear()
            problem._remesh_requested_inside_solve = False
            problem.invalidate_cached_mesh_data()

    def assign_ca(self, problem, case):
        with self.operation("assign"):
            before_parameters = {name: float(problem.get_global_parameter(name).value)
                                 for name in sorted(problem.get_global_parameter_names())}
            before = self.snapshot(problem)["native"]
            problem.case = copy.deepcopy(case)
            problem.get_global_parameter("Ca_in").value = case["physics"]["ca_in"]
            problem.actions_after_change_in_global_parameter("Ca_in")
            preparation = model._prepare_stationary_bc_state(problem, False)
            after_parameters = {name: float(problem.get_global_parameter(name).value)
                                for name in sorted(problem.get_global_parameter_names())}
            after = self.snapshot(problem)["native"]
            if assignment_payload(before, before_parameters) != assignment_payload(after, after_parameters):
                raise Refusal("Ca notification/preparation changed serialized fields/history")
            if after_parameters != {**before_parameters, "Ca_in": case["physics"]["ca_in"]}:
                raise Refusal("Ca assignment changed another parameter")
            return preparation

    def measures(self, problem, case):
        values = corner._native_measures(problem, case)
        z, _ = problem.interface_polyline()
        return {**values, "frame_speed": problem.frame_speed(),
            "Lhat": (max(z) - min(z)) / case["physics"]["r_tube"],
            "physical_gas_mean_pressure": problem.observable("pressure", "gas") / values["gas_volume"]}

    def checkpoint(self, problem, d, output):
        with self.operation("checkpoint"):
            return model._checkpoint_stationary_state(problem, d["case"], output,
                len(model.stationary_bond_schedule(d["case"])) - 1, False)


def assignment_payload(snapshot, parameters):
    """a186 problem.py:10423–10445: exact parameter suffix, then BC trailer.

    Mask only the bound Ca scalar and the literal cache trailer. Every other
    native byte, including pins and histories, must match across assignment.
    No search for a floating value or untrusted pickle decoding is used.
    """
    marker = runner.snapshot_bc_cache_signature(snapshot)["bc_cache_marker"]
    trailer = runner._bc_cache_trailer(marker)
    def block(values):
        result = struct.pack("<q", len(values))
        for name, value in sorted(values.items()):
            encoded = name.encode("ascii")
            result += struct.pack("<q", len(encoded)) + encoded + struct.pack("<d", value)
        return result
    suffix = block(parameters) + trailer
    if "Ca_in" not in parameters or not snapshot.endswith(suffix):
        raise Refusal("native parameter suffix differs from pinned layout")
    return hashlib.sha256(snapshot[:-len(suffix)] + block({**parameters, "Ca_in": 0.0})).hexdigest()


def admission_for(record, d):
    admission = shared.exact(read_bound(record),
        {"schema", "policy", "grant", "not_after_utc", "operational_evidence"}, "prospective root admission")
    if (admission["schema"] != SCHEMA + "/admission" or admission["policy"] != d["policy_record"]
            or admission["grant"] != d["policy"]["budget"]):
        raise Refusal("prospective admission must bind exact policy and whole future grant")
    shared.check_time(admission["not_after_utc"])
    if not isinstance(admission["operational_evidence"], list) or not admission["operational_evidence"]:
        raise Refusal("root operational evidence is required")
    for evidence in admission["operational_evidence"]:
        shared.bound(evidence)
    return admission


def require_state(signature, case, marker):
    final.validate_signature(signature)
    if (signature.get("parameters") != {"Ca_in": case["physics"]["ca_in"], "Bo": case["physics"]["bond"]}
            or signature["bc_cache_marker"] != marker):
        raise Refusal("forcing or literal BC marker changed")


def native_identity(signature):
    """Full helper identity across owned mesh-file relocations.

    The helper's payload hash replaces only mesh-reference strings with their
    content hashes. The raw stream SHA remains diagnostic because owned copies
    have different filenames. Every other serialized byte and the literal BC
    marker are retained, as in the unchanged cold qualifier/checkpoint.
    """
    return {**signature, "serialized_state": {key: value for key, value in
        signature["serialized_state"].items() if key != "sha256"}}


def execution_command(command, declaration, admission_record):
    """Bind the supplied invocation to the inputs consumed before any claim."""
    if (not isinstance(command, list) or len(command) < 3
            or any(not isinstance(part, str) or not part for part in command)
            or command[:2] != [sys.executable, str(ROOT / DRIVER)]):
        raise Refusal("execution command must identify this interpreter and driver")
    try:
        args = argument_parser().parse_args(command[2:])
    except SystemExit as error:
        raise Refusal("execution command cannot be parsed") from error
    policy = declaration["policy"]
    if (not args.execute or args.check
            or str(args.case) != policy["case"]["path"]
            or str(args.out) != policy["output"]
            or {"path": str(args.policy), "sha256": args.policy_sha256}
                != declaration["policy_record"]
            or {"path": str(args.admission), "sha256": args.admission_sha256}
                != admission_record):
        raise Refusal("execution command differs from consumed case/output/policy/admission")
    return list(command)


def execute_step(declaration, admission_record, *, command, backend=None):
    """Execute exactly one admitted step; no retry or accepted partial output."""
    d = declaration
    command = execution_command(command, d, admission_record)
    if prepare_step(d["policy_record"], component=d["component"], environment=d["environment"]) != d:
        raise Refusal("checked step declaration drift")
    admission = admission_for(admission_record, d)
    backend = NativeBackend() if backend is None else backend
    backend.require_supported()  # Metadata support check; no native imports or numerical grant.
    parent, policy = d["parent"], d["policy"]
    output = Path(policy["output"])
    budget = Budget(d)
    budget.admission_deadline = admission["not_after_utc"]
    manifest = {"schema": "pyoomph-runner-manifest-v1", "argv": command,
        "case_path": policy["case"]["path"],
        "case_file": policy["case"]["path"], "case_sha256": policy["case"]["sha256"],
        "case_id": d["case"]["case_id"], "case_fields_used": list(model.CASE_FIELDS_USED),
        "component": d["component"], "component_commit": d["component"]["head"],
        "pyoomph": d["environment"], "azimuthal_stability": False,
        "corner_lineage": d["corner_lineage"], "ca_lineage": d["ca_lineage"],
        "restart": parent["restart"], "ca_step_policy": d["policy_record"],
        "runner": {"path": str(ROOT / DRIVER), "sha256": policy["driver_sha256"]},
        "execution_admission": admission_record, "operational_qualification": "EXTERNAL_ROOT_REQUIRED"}
    created = False
    def claim_runtime():
        nonlocal created
        shared.claim_output(output, policy["output_identity"], manifest)
        created = True
        runner.append_progress(output, {"event": "ca_step_start"}, first=True)
    try:
        budget.claim(before_claim=claim_runtime)
        with backend.session(d, output, budget) as problem:  # noqa: SIM117 - restore guards before backend cleanup.
            with backend.guards(problem, budget) as phase:
                runner.verify_restart_artifacts(parent["restart"])
                backend.load(problem, d, output)  # Always the parent's OWN case.
                backend.verify_runtime(problem, parent["case"])
                zero = backend.signature(problem)
                if native_identity(zero) != native_identity(parent["signature"]):
                    raise Refusal("zero-update parent full signature/payload differs")
                require_state(zero, parent["case"], parent["signature"]["bc_cache_marker"])
                budget.debit("measure_calls")
                measured_parent = backend.measures(problem, parent["case"])
                corner.qualification_measures(measured_parent, parent["case"])
                if any(corner._finite(measured_parent, key) != parent["producer_scalars"][key] for key in METRICS):
                    raise Refusal("zero-update parent producer metrics differ")
                if backend.signature(problem) != zero:
                    raise Refusal("parent measurement mutated its full state")
                if admit_parent(policy["parent"], component=d["component"], environment=d["environment"]) != parent:
                    raise Refusal("parent custody changed before Ca mutation")
                source_guards(d["component"], d["environment"])
                if runner.pyoomph_revision() != d["environment"]:
                    raise Refusal("environment changed before Ca mutation")
                snapshot = backend.snapshot(problem)
                try:
                    preparation = backend.assign_ca(problem, d["case"])
                    backend.verify_runtime(problem, d["case"])
                    assigned = backend.signature(problem)
                    marker = zero["bc_cache_marker"] if preparation is None else preparation["after"]["bc_cache_marker"]
                    if marker not in {zero["bc_cache_marker"], "stationary"}:
                        raise Refusal("unsupported native BC preparation transition")
                    require_state(assigned, d["case"], marker)
                    if any(assigned[key] != zero[key] for key in ("arrays", "layout", "time", "volume", "frame_speed")):
                        raise Refusal("Ca assignment changed parent fields/layout/history")
                    phase["polish"] = True
                    try:
                        polish = model.polish_confined_state(problem, d["case"], output, "ca-step")
                    finally:
                        phase["polish"] = False
                    if phase["denied"]:
                        raise Refusal("caught native guard denial remains sticky")
                    guard = getattr(backend, "_guard", None)
                    if (guard is not None and guard.hook is not None
                            and (guard.hook.active is not False or polish.get("updates_total") != guard.hook.updates
                                 or polish.get("remeshes_total") != phase["completed_remeshes"])):
                        raise Refusal("owned polish callback/remesh receipt differs")
                    callbacks = polish.get("updates_total")
                    remeshes = polish.get("remeshes_total")
                    stage_callbacks = polish.get("stage_updates")
                    if (polish.get("status") != "converged" or type(callbacks) is not int
                            or not 0 <= callbacks <= SOURCE_CAPS["callbacks_total"]
                            or type(stage_callbacks) is not int or not 0 <= stage_callbacks <= min(
                                SOURCE_CAPS["callbacks_per_mesh"], d["case"]["solve"]["max_newton_iterations"])
                            or type(remeshes) is not int or not 0 <= remeshes <= SOURCE_CAPS["completed_remeshes"]):
                        raise Refusal("bounded polish did not provide finite callback/remesh evidence")
                    backend.verify_runtime(problem, d["case"])
                    budget.debit("measure_calls")
                    warm = backend.measures(problem, d["case"])
                    corner.qualification_measures(warm, d["case"])
                    polished_signature = backend.signature(problem)
                    require_state(polished_signature, d["case"], phase.get("bc_marker", assigned["bc_cache_marker"]))
                    budget.debit("checkpoint_calls")
                    checkpoint = backend.checkpoint(problem, d, output)
                    budget.debit("measure_calls")
                    restored = backend.measures(problem, d["case"])
                    corner.qualification_measures(restored, d["case"])
                    backend.verify_runtime(problem, d["case"])
                    after = backend.signature(problem)
                    require_state(after, d["case"], phase.get("bc_marker", assigned["bc_cache_marker"]))
                    if (any(polished_signature[key] != after[key] for key in
                            ("arrays", "parameters", "layout", "time", "volume", "frame_speed"))
                            or polished_signature["serialized_state"]["payload_sha256"]
                                != after["serialized_state"]["payload_sha256"]):
                        raise Refusal("portable checkpoint changed full fields/pins/layout/history")
                    if not math.isclose(warm["stationary_residual_linf"], restored["stationary_residual_linf"],
                                        rel_tol=1e-12, abs_tol=1e-12):
                        raise Refusal("checkpoint residual exceeds unchanged helper tolerance")
                except BaseException as primary:
                    try:
                        backend.restore(problem, snapshot)
                        backend.verify_runtime(problem, parent["case"])
                        if backend.signature(problem) != zero:
                            raise Refusal("failed Ca step rollback did not restore the exact parent")
                    except BaseException as rollback:  # noqa: BLE001 - rollback must not replace the primary failure.
                        primary.add_note("rollback unverified: " + repr(rollback))
                    raise
        # Context cleanup and all potentially failing checks precede success.
        candidate = runner.validate_restart(output / checkpoint["resume_packet"], d["case"],
            policy["case"]["sha256"], component=d["component"], environment=d["environment"],
            azimuthal_stability=False)
        if candidate["roundtrip"]["after"] != after:
            raise Refusal("portable checkpoint signature differs from full restoration")
        cold = output / "cold"
        cold.mkdir(mode=0o700)
        shared.exclusive(cold / "run-manifest.json", {**manifest, "cold_child": candidate})
        runner.append_progress(cold, {"event": "ca_child_cold_start"}, first=True)
        cold_parent = {**parent, "case": d["case"], "restart": candidate,
            "signature": after, "producer_scalars": {key: restored[key] for key in METRICS},
            "qualification": {"measurements": [restored]}}
        with backend.session({**d, "parent": cold_parent}, cold, budget) as problem:  # noqa: SIM117 - guards exit before session cleanup.
            with backend.guards(problem, budget):
                backend.load(problem, {**d, "parent": cold_parent}, cold)
                backend.verify_runtime(problem, d["case"])
                cold_before = backend.signature(problem)
                if native_identity(cold_before) != native_identity(after):
                    raise Refusal("fresh cold child full signature differs")
                budget.debit("measure_calls")
                cold_values = backend.measures(problem, d["case"])
                corner.qualification_measures(cold_values, d["case"])
                cold_after = backend.signature(problem)
                if cold_values != restored or cold_after != cold_before:
                    raise Refusal("fresh cold child measures/history differ")
        values = corner.qualification_measures(restored, d["case"])
        result = {**restored, **values["measures"], "schema": SCHEMA + "/result",
            "status": "completed", "scientific_status": "checks_passed", "checks": values["checks"],
            "completion_reached": True, "phase_completion_reached": True,
            "problem": "finite_gas_bubble", "azimuthal_stability": False,
            "ca_in": d["case"]["physics"]["ca_in"], "bond": d["case"]["physics"]["bond"],
            "corner_lineage": d["corner_lineage"], "corner_refinement_active": True,
            "ca_lineage": d["ca_lineage"], "native_qualified": True,
            "execution_policy": d["policy_record"], "execution_admission": admission_record,
            "permanent_claim": file_record(Path(d["ledger_authority"]["ledger_root"]) /
                "actions" / (policy["action_id"] + ".json")),
            "whole_path_claim": file_record(Path(d["ledger_authority"]["ledger_root"]) /
                "grants" / (d["grant"]["grant_id"] + ".json")),
            "producer_restart": candidate, "before": cold_before, "after": cold_after,
            "measurements": [restored, cold_values], "pre_checkpoint_measures": warm,
            "cold_session": {"before": cold_before, "after": cold_after, "measurements": cold_values},
            "producer_scalar_agreement": {key: cold_values[key] == restored[key] for key in METRICS},
            "stationary_phase": {"stop_after_bond_index": candidate["stage"]["bond_index"],
                "attained_bond": candidate["stage"]["bond"], "case_target_bond": d["case"]["physics"]["bond"],
                "case_target_reached": True, "verified_checkpoint": checkpoint},
            "observations": {"U": corner._finite(restored, "frame_speed"),
                "Lhat": corner._finite(restored, "Lhat"),
                "physical_gas_mean_pressure": corner._finite(restored, "physical_gas_mean_pressure"),
                "step_callbacks_observed": callbacks, "completed_remeshes_observed": remeshes,
                "actual_updates": None, "actual_update_status": "UNOBSERVED",
                "outer_solve_wrappers": phase["solve_calls"],
                "stationary_entry_wrappers": phase["stationary_entry_wrappers"],
                "native_entry_accounting": "legacy native_solve_entries counts outer and nested stationary wrappers separately",
                "restore_accounting": "restore and nested load_state are separate wrapper debits for one restoration",
                "owned_hook_additions": phase["owned_hook_additions"],
                "native_bc_transitions": phase["bc_transitions"],
                "mesh_transitions": phase["mesh_transitions"], "fresh_cold_child_verified": True},
            "budget": budget.receipt(), "source_caps": SOURCE_CAPS,
            "operational_qualification": "EXTERNAL_ROOT_REQUIRED",
            "claim": "One fixed-Bond Ca step; branch identity and dominance are unestablished"}
        final.validate_final_summary(result, d["case"], candidate)
        validate_measurement_proof(result, candidate, result, d["case"], ordinary=False)
        if admit_parent(policy["parent"], component=d["component"], environment=d["environment"]) != parent:
            raise Refusal("immutable parent changed during step")
        for record in (d["policy_record"], policy["path"], policy["case"], policy["attempt"], policy["budget"]):
            shared.bound(record)
        source_guards(d["component"], d["environment"])
        if runner.pyoomph_revision() != d["environment"]:
            raise Refusal("environment changed during step")
        admission_for(admission_record, d)
        shared.check_time(policy["not_after_utc"])
        shared.check_time(d["path"]["not_after_utc"])
        shared.check_time(d["grant"]["not_after_utc"])
        if shared.directory_identity(output) != {key: policy["output_identity"]["directory"][key]
                                                  for key in ("device", "inode", "uid", "mode")}:
            raise Refusal("output identity changed during step")
        runner.append_progress(output, {"event": "ca_step_complete", "budget": budget.receipt()})
        shared.exclusive(output / "summary.json", result)  # LAST write on success.
    except BaseException as error:
        if created:
            try:
                budget.record_failure(error)
                shared.exclusive(output / "ca-step-failure.json", {"schema": SCHEMA + "/failure",
                    "native_qualified": False, "status": "unqualified", "refunds": False,
                    "error": type(error).__name__ + ": " + str(error),
                    "error_notes": list(getattr(error, "__notes__", ())), "budget": budget.receipt()})
            except BaseException as cleanup:  # noqa: BLE001 - retain the primary failure through receipt cleanup.
                error.add_note("failure publication could not complete: " + repr(cleanup))
        raise
    return result


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--execute", action="store_true")
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--admission-sha256")
    return parser


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = argument_parser().parse_args(arguments)
    try:
        if args.check and (args.admission or args.admission_sha256):
            raise Refusal("--check cannot be combined with execution admission")
        if args.execute and (args.admission is None or args.admission_sha256 is None):
            raise Refusal("execution requires prospective bound root admission and grant")
        record = {"path": str(args.policy), "sha256": args.policy_sha256}
        policy = read_bound(record)
        if (not isinstance(policy.get("case"), dict)
                or str(args.case) != policy["case"]["path"]
                or str(args.out) != policy.get("output")):
            raise Refusal("real case/--out must equal exact policy inputs")
        d = prepare_step(record)
        result = d if args.check else execute_step(d,
            {"path": str(args.admission), "sha256": args.admission_sha256},
            command=[sys.executable, str(ROOT / DRIVER), *arguments])
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
        print("Refusal: " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
