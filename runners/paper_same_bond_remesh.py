"""Parent-bound same-Bond mesh regeneration; native work requires separate admission.

Metadata checking imports no native solver and consumes no grant. A new action
reserves a whole separately supplied grant before native construction. Historical
expenditure is retained as supplied, including explicitly unknown totals.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import operator
import os
import re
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
from runners import run_paper_case as runner

SCHEMA = "herrada-same-bond-remesh-v2"
DRIVER = "runners/paper_same_bond_remesh.py"
CAPS = {
    "construct",
    "initialise",
    "load_state",
    "save_state",
    "get_residuals",
    "snapshot",
    "restore",
    "native_solve_entries",
    "newton_allowance",
    "remesh_attempts",
    "checkpoint_calls",
    "measure_calls",
}
# Necessary success-path lower bounds, not sufficient production allowances.
# Each loader: 5 snapshots, 1 restore, 1 direct load and 1 residual.
# Checkpoint: 6 snapshots, 1 restore, 1 direct load/save and 2 residuals.
# The remeshing-enabled solve adds one snapshot before its first Newton entry.
# a186 snapshot calls save_state; restore calls load_state. Four measures add
# four residual calls. Remeshing/recovery may require additional charged calls.
LIFECYCLE_MINIMA = {
    "construct": 2,
    "initialise": 2,
    "measure_calls": 4,
    "load_state": 6,
    "save_state": 18,
    "snapshot": 17,
    "restore": 3,
    "get_residuals": 8,
}

POLICY_KEYS = {
    "schema",
    "action_id",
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
    "budget",
    "transfer",
    "polish",
    "not_after_utc",
}
GRANT_KEYS = {
    "schema",
    "grant_id",
    "action_id",
    "scope",
    "remaining_new_allowances",
    "ledger_authority",
    "prior_expenditure",
    "historical_totals",
    "not_after_utc",
}
GATES = {
    "newton": 1e-8,
    "pressure_boundary_absolute": 1e-6,
    "flux_absolute": 1e-8,
    "volume_relative": 1e-6,
}


class Refusal(ValueError):
    """A missing binding or failed qualification, without an implicit retry."""


def exact(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise Refusal(f"{label} requires exactly {sorted(keys)}")
    return value


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", value):
        raise Refusal("action/grant identifier is invalid")
    return value


def canonical(value, *, exists=True, directory=False):
    if not isinstance(value, str) or not value.startswith("/") or os.path.normpath(value) != value:
        raise Refusal("paths must be canonical absolute paths")
    path = Path(value)
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise Refusal("path aliases and symlinks are forbidden")
    if str(path.resolve(strict=exists)) != value:
        raise Refusal("path is not canonical")
    if exists and (not path.is_dir() if directory else not path.is_file()):
        raise Refusal("bound path has the wrong file type")
    if exists and not directory and path.stat().st_nlink != 1:
        raise Refusal("hard-link path aliases are forbidden")
    return path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bound(record):
    exact(record, {"path", "sha256"}, "file record")
    if not isinstance(record["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", record["sha256"]):
        raise Refusal("file record requires SHA-256")
    path = canonical(record["path"])
    if digest(path) != record["sha256"]:
        raise Refusal("bound input bytes changed: " + str(path))
    return path


def read_object(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise Refusal("duplicate JSON key")
            result[key] = value
        return result

    def invalid(value):
        raise Refusal("non-finite JSON number: " + value)

    try:
        value = json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_constant=invalid)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise Refusal("invalid JSON input") from error
    if not isinstance(value, dict):
        raise Refusal("JSON input must be an object")

    # Also reject overflowed finite-looking literals, e.g. 1e999.
    def finite(item):
        if isinstance(item, float) and not math.isfinite(item):
            raise Refusal("non-finite JSON value")
        if isinstance(item, dict):
            for child in item.values():
                finite(child)
        elif isinstance(item, list):
            for child in item:
                finite(child)

    finite(value)
    return value


def check_time(value):
    try:
        valid = isinstance(value, str) and re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z", value
        )
        stop = datetime.fromisoformat(value) if valid else None
    except ValueError as error:
        raise Refusal("deadline must be RFC3339 UTC ending Z") from error
    if (
        stop is None
        or stop.utcoffset() is None
        or stop.utcoffset().total_seconds()
        or datetime.now(UTC) >= stop
    ):
        raise Refusal("deadline expired or is not UTC")


def exclusive(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(Path(path).parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_source(component):
    runner.require_clean_source(component)
    if runner.component_revision(ROOT) != component:
        raise Refusal("source revision or cleanliness changed")
    actual = ROOT / DRIVER
    stored = runner._git(ROOT, "show", f"{component['head']}:{DRIVER}")
    if stored is None or actual.read_bytes() != stored:
        raise Refusal("same-Bond driver must be committed with these exact bytes")
    return hashlib.sha256(stored).hexdigest()


def grant_for(policy):
    grant = exact(read_object(bound(policy["budget"])), GRANT_KEYS, "new-action grant")
    identifier(grant["grant_id"])
    check_time(grant["not_after_utc"])
    expected = {
        key: policy[key]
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
    if (
        grant["schema"] != SCHEMA + "/budget"
        or grant["action_id"] != policy["action_id"]
        or grant["scope"] != expected
    ):
        raise Refusal("grant does not bind this action and its exact inputs/output")
    caps = exact(grant["remaining_new_allowances"], CAPS, "explicit remaining new allowances")
    if any(type(value) is not int or value <= 0 for value in caps.values()):
        raise Refusal("every new allowance must be a positive integer")
    if any(caps[key] < floor for key, floor in LIFECYCLE_MINIMA.items()):
        raise Refusal("allowances below the deterministic lifecycle minimum")
    if any(
        caps[key] != 1 for key in ("remesh_attempts", "native_solve_entries", "checkpoint_calls")
    ):
        raise Refusal(
            "this interface permits one remesh, native solve entry and checkpoint sequence"
        )
    prior = grant["prior_expenditure"]
    if not isinstance(prior, list) or not prior:
        raise Refusal("immutable prior-expenditure references are required")
    for record in prior:
        bound(record)
    totals = exact(
        grant["historical_totals"],
        {"scope", "campaign_total_known", "actual_updates", "remesh_attempts"},
        "historical totals",
    )
    if (
        not isinstance(totals["scope"], str)
        or not totals["scope"]
        or type(totals["campaign_total_known"]) is not bool
    ):
        raise Refusal("historical scope and known/unknown status are required")
    for key in ("actual_updates", "remesh_attempts"):
        value = totals[key]
        if value is not None and (type(value) is not int or value < 0):
            raise Refusal("historical actual counts must be nonnegative integers or null")
        if totals["campaign_total_known"] and value is None:
            raise Refusal("known campaign totals cannot contain unknown counts")
    authority = exact(
        read_object(bound(grant["ledger_authority"])),
        {"schema", "campaign_id", "ledger_root", "prior_expenditure", "historical_totals"},
        "persistent ledger authority",
    )
    if (
        authority["schema"] != SCHEMA + "/ledger"
        or not isinstance(authority["campaign_id"], str)
        or not authority["campaign_id"]
        or authority["prior_expenditure"] != prior
        or authority["historical_totals"] != totals
    ):
        raise Refusal("ledger authority differs from immutable prior history")
    ledger = canonical(authority["ledger_root"], directory=True)
    for name in ("actions", "grants", "events"):
        canonical(str(ledger / name), directory=True)
    canonical(str(ledger / "lock"))
    return grant, authority


def ensure_unused(ledger, action_id, grant_id):
    """Refuse either identity, including a crash between the two claim indexes."""
    for path in (
        ledger / "events" / action_id,
        ledger / "actions" / (action_id + ".json"),
        ledger / "grants" / (grant_id + ".json"),
    ):
        if path.exists() or path.is_symlink():
            raise Refusal("persistent action/grant replay refused")
    # The grant claim is the first durable write. Its embedded action ID is
    # authoritative even when a crash prevented the secondary action index.
    for path in sorted((ledger / "grants").iterdir()):
        canonical(str(path))
        claim = read_object(path)
        if (
            claim.get("schema") != SCHEMA + "/claim"
            or not isinstance(claim.get("action_id"), str)
            or not isinstance(claim.get("grant_id"), str)
        ):
            raise Refusal("unreadable/corrupt persistent grant claim; reconciliation required")
        if claim["action_id"] == action_id or claim["grant_id"] == grant_id:
            raise Refusal("persistent action/grant replay refused")


def directory_identity(path, *, timestamps=False):
    path = canonical(str(path), directory=True)
    st = path.stat()
    if st.st_uid != os.geteuid():
        raise Refusal("attempt/output directory is not owned by the current user")
    result = {"device": st.st_dev, "inode": st.st_ino, "uid": st.st_uid, "mode": st.st_mode}
    if timestamps:
        result.update(mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns)
    return result


def validate_attempt(policy, case, component, environment):
    record_path = bound(policy["attempt"])
    attempt = exact(
        read_object(record_path),
        {"schema", "attempt_id", "created_at", "manifest"},
        "standard attempt",
    )
    directory = record_path.parent
    if (
        record_path.name != "attempt.json"
        or directory.parent.name != "attempts"
        or attempt["schema"] != "pyoomph-attempt-v1"
        or directory.name != attempt["attempt_id"]
    ):
        raise Refusal("attempt identity/path differs from standard helper contract")
    try:
        created = datetime.fromisoformat(attempt["created_at"])
    except (TypeError, ValueError) as error:
        raise Refusal("attempt creation timestamp is malformed") from error
    if (
        created.utcoffset() is None
        or created.utcoffset().total_seconds() != 0
        or created > datetime.now(UTC)
    ):
        raise Refusal("attempt creation timestamp is not a past UTC instant")
    for name in ("base", "segments"):
        child = canonical(str(directory / name), directory=True)
        if any(child.iterdir()):
            raise Refusal("standard attempt already contains run/segment history")
    launch = read_object(bound(attempt["manifest"]))
    if (
        launch.get("schema") != "pyoomph-run-manifest-v1"
        or launch.get("case") != policy["case"]
        or launch.get("case_id") != case["case_id"]
        or launch.get("fem_commit") != component["head"]
        or launch.get("pyoomph_commit") != policy["pyoomph_commit"]
        or launch.get("core_sha256") != policy["native_core_sha256"]
        or launch.get("runner") != {"path": str(ROOT / DRIVER), "sha256": policy["driver_sha256"]}
    ):
        raise Refusal("attempt launch manifest differs from exact case/source/driver/environment")
    receipt = read_object(bound(launch.get("environment_receipt")))
    py = receipt.get("pyoomph")
    interpreter = receipt.get("interpreter")
    if not isinstance(py, dict) or not isinstance(interpreter, dict):
        raise Refusal("attempt environment pyoomph/interpreter records must be objects")
    if (
        receipt.get("schema") != "pyoomph-environment-v1"
        or receipt.get("compatible") is not True
        or py.get("resolved_commit") != policy["pyoomph_commit"]
        or py.get("locked_commit") != policy["pyoomph_commit"]
        or py.get("core_sha256") != policy["native_core_sha256"]
        or not environment.get("interpreter", {}).get("executable")
        or interpreter.get("path") != environment.get("interpreter", {}).get("executable")
    ):
        raise Refusal("attempt environment receipt differs from selected interpreter/core pin")
    output = canonical(policy["output"], exists=False)
    if output != directory / "runtime":
        raise Refusal("output must be this exact standard attempt runtime")
    identity = exact(policy["output_identity"], {"mode", "parent", "directory"}, "output identity")
    if identity["parent"] != directory_identity(directory):
        raise Refusal("attempt directory identity changed")
    if identity["mode"] == "absent":
        if identity["directory"] is not None or output.exists():
            raise Refusal("absent output identity was reused")
    elif identity["mode"] == "precreated_empty":
        if identity["directory"] != directory_identity(output, timestamps=True) or any(
            output.iterdir()
        ):
            raise Refusal("helper runtime is occupied/reused or its identity changed")
    else:
        raise Refusal("unsupported output ownership mode")
    return output


def claim_output(output, identity, manifest):
    """Initially claim an empty directory with an exclusive first manifest.

    Later path-based writes require the caller's continued operational custody.
    """
    if directory_identity(output.parent) != identity["parent"]:
        raise Refusal("attempt parent changed before output claim")
    if identity["mode"] == "absent":
        output.mkdir(mode=0o700)
    else:
        if directory_identity(output, timestamps=True) != identity["directory"]:
            raise Refusal("runtime identity changed before exclusive claim")
    fd = os.open(output, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if (st.st_dev, st.st_ino, st.st_uid) != (
            output.stat().st_dev,
            output.stat().st_ino,
            os.geteuid(),
        ):
            raise Refusal("runtime directory changed during exclusive claim")
        if identity["mode"] == "precreated_empty":
            expected = identity["directory"]
            if (
                st.st_dev,
                st.st_ino,
                st.st_uid,
                st.st_mode,
                st.st_mtime_ns,
                st.st_ctime_ns,
            ) != tuple(
                expected[k] for k in ("device", "inode", "uid", "mode", "mtime_ns", "ctime_ns")
            ):
                raise Refusal("runtime fingerprint changed before manifest claim")
        if os.listdir(fd):
            raise Refusal("runtime is not empty at exclusive claim")
        raw = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        file_fd = os.open(
            "run-manifest.json",
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=fd,
        )
        with os.fdopen(file_fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.fsync(fd)
        if os.listdir(fd) != ["run-manifest.json"]:
            raise Refusal("runtime gained foreign entries during initial manifest claim")
        if (output.stat().st_dev, output.stat().st_ino) != (st.st_dev, st.st_ino):
            raise Refusal("runtime path replaced after first manifest claim")
    finally:
        os.close(fd)


def admit(policy_record, *, component=None, environment=None):
    """Check immutable metadata only; neither consume a grant nor authorise native work."""
    policy = exact(read_object(bound(policy_record)), POLICY_KEYS, "same-Bond policy")
    if policy["schema"] != SCHEMA or policy["transfer"] != "native_remesher_default_interpolator":
        raise Refusal("unsupported same-Bond policy or field transfer")
    identifier(policy["action_id"])
    polish = exact(policy["polish"], {"method", "relaxation"}, "single-entry polish method")
    relaxation = polish["relaxation"]
    if (
        polish["method"] != "single-entry-no-recovery"
        or type(relaxation) not in (int, float)
        or not math.isfinite(relaxation)
        or not 0 < relaxation <= 1
    ):
        raise Refusal("explicit positive damping <=1 and single-entry/no-recovery method required")
    check_time(policy["not_after_utc"])
    component = runner.component_revision(ROOT) if component is None else component
    environment = runner.pyoomph_revision() if environment is None else environment
    own_hash = verify_source(component)
    runner.require_pinned_environment(environment)
    if (
        policy["source_commit"] != component["head"]
        or policy["driver_sha256"] != own_hash
        or policy["pyoomph_commit"] != model.PYOOMPH_COMMIT
        or environment["commit"] != model.PYOOMPH_COMMIT
        or policy["native_core_sha256"] != environment["native_core"]["sha256"]
    ):
        raise Refusal("policy source/environment pin differs")
    case_path = bound(policy["case"])
    case = model.read_case(case_path)
    if (
        case["physics"]["problem"] != "finite_gas_bubble"
        or case["mesh"]["template"] != "PaperCornerRefinedMesh"
        or case["mesh"]["remeshing"] is not True
        or any(case["tolerances"][key] != value for key, value in GATES.items())
    ):
        raise Refusal("requires unchanged finite-gas active Corner model and five gates")
    packet_path = bound(policy["packet"])
    raw_packet = read_object(packet_path)
    meshes = raw_packet.get("meshes")
    if not isinstance(meshes, list) or not meshes:
        raise Refusal("parent packet requires bound mesh records")
    for record in (raw_packet.get("parent_manifest"), raw_packet.get("state"), *meshes):
        if not isinstance(record, dict):
            raise Refusal("parent packet artifact record is malformed")
        canonical(record.get("path"))
    raw_manifest = read_object(canonical(raw_packet["parent_manifest"]["path"]))
    canonical(raw_manifest.get("case_path"))
    canonical(raw_manifest.get("case_file"))
    restart = runner.validate_restart(
        packet_path,
        case,
        policy["case"]["sha256"],
        component=component,
        environment=environment,
        azimuthal_stability=False,
    )
    for record in (
        restart["packet"],
        restart["parent_manifest"],
        restart["state"],
        *restart["meshes"],
    ):
        bound({key: record[key] for key in ("path", "sha256")})
    summary_path = bound(policy["summary"])
    if summary_path != Path(restart["parent_manifest"]["path"]).parent / "summary.json":
        raise Refusal("requires canonical parent summary")
    lineage = corner.validate_variant_parent(
        restart, case, policy["case"]["sha256"], policy["summary"]["sha256"]
    )
    summary = read_object(summary_path)
    corner.validate_qualified_summary(summary, case, restart)
    if (
        restart["stage"]["kind"] != "completed_polish"
        or restart["state"]["format"] != "portable_file"
    ):
        raise Refusal("requires qualified portable completed parent; never relabel pending")
    attempt = canonical(policy["parent_attempt_root"], directory=True)
    if not Path(restart["parent_manifest"]["path"]).is_relative_to(attempt):
        raise Refusal("parent attempt does not contain its bound manifest")
    output = validate_attempt(policy, case, component, environment)
    if output.is_relative_to(ROOT) or output.is_relative_to(attempt):
        raise Refusal("output must be separate from source and the entire prior attempt")
    if ROOT.is_relative_to(output) or attempt.is_relative_to(output):
        raise Refusal("output cannot enclose the source or parent attempt")
    grant, authority = grant_for(policy)
    ledger = Path(authority["ledger_root"])
    if any(
        ledger.is_relative_to(path) or path.is_relative_to(ledger)
        for path in (output, ROOT, attempt)
    ):
        raise Refusal("persistent ledger must be separate from output/source/parent")
    ensure_unused(ledger, policy["action_id"], grant["grant_id"])
    return {
        "schema": SCHEMA + "/checked",
        "policy_record": copy.deepcopy(policy_record),
        "policy": policy,
        "case": case,
        "restart": restart,
        "corner_lineage": lineage,
        "component": component,
        "environment": environment,
        "grant": grant,
        "ledger_authority": authority,
        "metadata_checked": True,
        "native_authorised": False,
        "operational_admission_proved": False,
    }


class Budget:
    """Irrevocable whole-grant claim plus durable before-call debit events."""

    def __init__(self, declaration):
        self.d = declaration
        self.used = dict.fromkeys(CAPS, 0)
        self.sequence = 0
        self.claimed = False  # Complete initialisation, not durable reservation.
        self.reservation_state = "NOT_ATTEMPTED"
        self.admission_deadline = None

    def claim(self):
        d, policy = self.d, self.d["policy"]
        # All references and caps are rechecked before entering the ledger lock.
        grant, authority = grant_for(policy)
        if grant != d["grant"] or authority != d["ledger_authority"]:
            raise Refusal("budget binding drift")
        ledger = Path(authority["ledger_root"])
        fd = os.open(ledger / "lock", os.O_RDWR | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            action = ledger / "actions" / (policy["action_id"] + ".json")
            slot = ledger / "grants" / (grant["grant_id"] + ".json")
            ensure_unused(ledger, policy["action_id"], grant["grant_id"])
            claim = {
                "schema": SCHEMA + "/claim",
                "action_id": policy["action_id"],
                "grant_id": grant["grant_id"],
                "policy": d["policy_record"],
                "grant": policy["budget"],
                "whole_new_allowance_reserved": grant["remaining_new_allowances"],
                "prior_expenditure": grant["prior_expenditure"],
                "historical_totals": grant["historical_totals"],
                "actual_updates": None,
                "actual_update_status": "UNOBSERVED",
                "refunds": False,
            }
            self.reservation_state = "UNKNOWN"
            exclusive(slot, claim)
            self.reservation_state = "RESERVED"
            exclusive(action, claim)
            self.events = ledger / "events" / policy["action_id"]
            self.events.mkdir(mode=0o700)
            self.claimed = True
        finally:
            os.close(fd)

    def debit(self, operation, units=1):
        if (
            not self.claimed
            or self.reservation_state != "RESERVED"
            or operation not in CAPS
            or type(units) is not int
            or units <= 0
        ):
            raise Refusal("unclaimed or invalid native debit")
        check_time(self.d["policy"]["not_after_utc"])
        check_time(self.d["grant"]["not_after_utc"])
        if self.admission_deadline is not None:
            check_time(self.admission_deadline)
        limit = self.d["grant"]["remaining_new_allowances"][operation]
        if self.used[operation] + units > limit:
            raise Refusal("new-action allowance exhausted: " + operation)
        self.used[operation] += units
        self.sequence += 1
        exclusive(
            self.events / f"{self.sequence:06d}.json",
            {
                "schema": SCHEMA + "/debit",
                "operation": operation,
                "reserved_units": units,
                "reserved_cumulative": dict(self.used),
                "before_native_call": True,
                "actual_updates": None,
                "actual_update_status": "UNOBSERVED",
                "refunds": False,
            },
        )

    def record_failure(self, error):
        if self.claimed:
            self.sequence += 1
            exclusive(
                self.events / f"{self.sequence:06d}.json",
                {
                    "schema": SCHEMA + "/failure",
                    "status": "unqualified",
                    "refunds": False,
                    "error": type(error).__name__ + ": " + str(error),
                    "reserved_before_calls": dict(self.used),
                    "actual_updates": None,
                },
            )

    def receipt(self):
        return {
            "reserved_before_calls": dict(self.used),
            "whole_grant_spent": True if self.reservation_state == "RESERVED" else None,
            "reservation_state": self.reservation_state,
            "claim_initialised": self.claimed,
            "actual_updates": None,
            "actual_update_status": "UNOBSERVED",
            "refunds": False,
            "prior_expenditure": self.d["grant"]["prior_expenditure"],
            "historical_totals": self.d["grant"]["historical_totals"],
        }


class NativeEntryAccounting:
    """Pure before-entry guard used by the lazy native hook and test doubles."""

    def __init__(self, problem, phase, budget):
        self.problem, self.phase, self.budget = problem, phase, budget

    def before_newton(self):
        if not self.phase["polish"]:
            raise Refusal("native Newton entry outside the single bound polish")
        allowance = self.problem.max_newton_iterations
        if type(allowance) is not int or allowance <= 0:
            raise Refusal("native Newton allowance is not a positive integer")
        self.budget.debit("native_solve_entries")
        self.budget.debit("newton_allowance", allowance)

    def after_step(self):
        self.phase["callbacks"] += 1

    def before_remesh(self):
        if not self.phase["explicit_remesh"]:
            raise Refusal("implicit remesh refused")


def install_call_guards(problem, phase, budget):
    """Guard native boundaries without changing BC markers or native registries."""
    methods = {
        "initialise": "initialise",
        "load_state": "load_state",
        "save_state": "save_state",
        "get_residuals": "get_residuals",
        "_snapshot_state": "snapshot",
        "_restore_state": "restore",
    }
    originals = {}
    for name, operation in methods.items():
        original = getattr(problem, name)
        originals[name] = original

        def guarded(*args, _original=original, _operation=operation, **kwargs):
            budget.debit(_operation)
            return _original(*args, **kwargs)

        setattr(problem, name, guarded)
    original_remesh = problem.force_remesh
    originals["force_remesh"] = original_remesh

    def remesh(*args, **kwargs):
        if not phase["explicit_remesh"]:
            raise Refusal("automatic/unbound remesh refused")
        budget.debit("remesh_attempts")
        return original_remesh(*args, **kwargs)

    problem.force_remesh = remesh
    return originals


class NativeBackend:
    """Lazy native adapter; software tests inject a separate backend instead."""

    def dependencies(self):
        """Lazy seam for software doubles; production uses exact pinned classes."""
        from pyoomph.generic.problem import GenericProblemHooks
        from pyoomph.meshes.interpolator import InternalInterpolator

        from runners.extract_paper_port import preserving_context

        return GenericProblemHooks, InternalInterpolator, preserving_context

    @contextmanager
    def session(self, d, directory, budget):
        # Imports and construction are intentionally below the external admission boundary.
        budget.debit("construct")
        GenericProblemHooks, interpolator_class, preserving_context = self.dependencies()

        context = model.build_problem(d["case"], initial_bond=d["restart"]["stage"]["bond"])
        problem = context
        phase = {"polish": False, "explicit_remesh": False, "callbacks": 0, "budget": budget}

        phase["expected_interpolator"] = interpolator_class
        accounting = NativeEntryAccounting(problem, phase, budget)

        class EntryGuard(GenericProblemHooks):
            def actions_before_newton_solve(self):
                accounting.before_newton()

            def actions_after_newton_step(self):
                accounting.after_step()

            def actions_before_remeshing(self, active_remeshers):
                accounting.before_remesh()

        problem += EntryGuard()
        originals = install_call_guards(problem, phase, budget)
        problem.inversion_remesh_max_retries = 0
        try:
            with preserving_context(context) as entered:
                if entered is not problem:
                    raise Refusal("problem context returned a foreign instance")
                problem.set_output_directory(str(directory / "solver"))
                problem.set_linear_solver("superlu")
                problem.set_c_compiler("system")
                problem.initialise()
                yield problem, phase
        finally:
            for name, original in originals.items():
                setattr(problem, name, original)

    def load(self, handle, d, output):
        from runners.extract_paper_port import copy_owned_inputs

        owned = copy_owned_inputs(d, output / "owned-inputs")
        restart = copy.deepcopy(d["restart"])
        restart["state"]["path"] = owned["state"]["path"]
        restart["meshes"] = [
            {**old, **new} for old, new in zip(restart["meshes"], owned["meshes"], strict=True)
        ]
        restart["mesh_exchange"] = owned["mesh_exchange"]
        model._load_stationary_restart(handle[0], d["case"], output, restart, False)

    def measures(self, handle, d):
        p = handle[0]
        handle[1]["budget"].debit("measure_calls")
        stage = d["restart"]["stage"]
        if (
            float(p.get_global_parameter("Bo").value) != stage["bond"]
            or float(p.get_global_parameter("Ca_in").value) != stage["ca_in"]
            or p.case != d["case"]
            or p._paper_mesh_template._get_template().corner_refinement_active is not True
            or p.get_bifurcation_tracking_mode() != ""
        ):
            raise Refusal("native forcing/case/template/tracking differs from parent")
        types, names = p.get_dof_description()
        if not all(isinstance(name, str) for name in names):
            raise Refusal("malformed native DOF names")
        indices = []
        for index in types:
            try:
                value = operator.index(index)
            except TypeError as error:
                raise Refusal("malformed native DOF type index") from error
            if isinstance(index, bool) or not 0 <= value < len(names):
                raise Refusal("native DOF type index out of range")
            indices.append(value)
        active = {names[index] for index in indices}
        if not {"globals/U", "gas_volume/pressure"}.issubset(active):
            raise Refusal("frame and gas-volume multipliers must remain free")
        values = corner._native_measures(p, d["case"])
        corner._require_native_checks(values, "same-Bond state")
        axial, radial = p.interface_polyline()  # Existing walker returns (z, r), not point pairs.
        profile = [[float(r), float(z)] for z, r in zip(axial, radial, strict=True)]
        return {
            **values,
            "frame_speed": p.frame_speed(),
            "interface_solver_r_z": profile,
            "interface_coordinate_order": ["r", "z"],
            "interface_coordinate_precision": "existing element-chain walker rounds coordinates to 12 decimals",
            "physical_gas_mean_pressure": p.observable("pressure", "gas") / values["gas_volume"],
            "gas_volume_target": model.case_geometry(d["case"]).volume,
            "gas_pressure_multiplier_is_physical_mean": False,
        }

    def remesh(self, handle, d):
        p, phase = handle
        expected = phase["expected_interpolator"]
        if not isinstance(expected, type) or p.mesh_interpolator is not expected:
            raise Refusal("native mesh interpolator differs from pinned InternalInterpolator class")
        observed = expected.__module__ + "." + expected.__qualname__
        phase["explicit_remesh"] = True
        try:
            if p.force_remesh() is not True:
                raise Refusal("explicit same-template remesh returned false/no-op")
        finally:
            phase["explicit_remesh"] = False
        return {"observed_interpolator_class": observed, "runtime_interpolator_verified": True}

    def polish(self, handle, d):
        p, phase = handle
        phase["polish"] = True
        try:
            p.solve(
                spatial_adapt=0,
                max_newton_iterations=d["grant"]["remaining_new_allowances"]["newton_allowance"],
                newton_relaxation_factor=d["policy"]["polish"]["relaxation"],
                do_not_set_IC=True,
                globally_convergent_newton=False,
            )
        finally:
            phase["polish"] = False
        return {
            "step_callbacks_observed": phase["callbacks"],
            "actual_updates": None,
            "actual_update_status": "UNOBSERVED",
        }

    def checkpoint(self, handle, d, output, budget):
        budget.debit("checkpoint_calls")
        return model._checkpoint_stationary_state(
            handle[0], d["case"], output, d["restart"]["stage"]["bond_index"], False
        )


def admission_for(record, declaration):
    value = exact(
        read_object(bound(record)),
        {"schema", "policy", "action_id", "output", "not_after_utc", "operational_evidence"},
        "separate execution admission",
    )
    if (
        value["schema"] != SCHEMA + "/admission"
        or value["policy"] != declaration["policy_record"]
        or value["action_id"] != declaration["policy"]["action_id"]
        or value["output"] != declaration["policy"]["output"]
    ):
        raise Refusal("execution admission differs from checked action")
    check_time(value["not_after_utc"])
    if not isinstance(value["operational_evidence"], list) or not value["operational_evidence"]:
        raise Refusal("separate operational evidence references required")
    for item in value["operational_evidence"]:
        bound(item)
    return value


def execute(declaration, admission_record, *, backend=None):
    """Run a separately admitted single action; failures remain spent/unqualified."""
    fresh = admit(
        declaration["policy_record"],
        component=declaration["component"],
        environment=declaration["environment"],
    )
    if fresh != declaration:
        raise Refusal("checked declaration drift")
    admission = admission_for(admission_record, declaration)
    budget = Budget(declaration)
    budget.admission_deadline = admission["not_after_utc"]
    output = Path(declaration["policy"]["output"])
    d = declaration
    manifest = {
        "schema": "pyoomph-runner-manifest-v1",
        "case_path": d["policy"]["case"]["path"],
        "case_file": d["policy"]["case"]["path"],
        "case_sha256": d["policy"]["case"]["sha256"],
        "case_id": d["case"]["case_id"],
        "case_fields_used": list(model.CASE_FIELDS_USED),
        "component": d["component"],
        "component_commit": d["component"]["head"],
        "pyoomph": d["environment"],
        "azimuthal_stability": False,
        "corner_lineage": d["corner_lineage"],
        "restart": d["restart"],
        "same_bond_action": d,
        "driver_sha256": d["policy"]["driver_sha256"],
        "runner": {"path": str(ROOT / DRIVER), "sha256": d["policy"]["driver_sha256"]},
        "argv": sys.argv,
        "execution_admission": admission_record,
        "operational_admission_proved_by_this_runner": False,
    }
    backend = NativeBackend() if backend is None else backend
    result = {
        "status": "failed",
        "scientific_status": "unqualified",
        "completion_reached": False,
        "phase_completion_reached": False,
        "action_id": d["policy"]["action_id"],
        "original_parent_immutable": None,
        "fresh_cold_verified": False,
        "original_process_full_history_equivalence": False,
        "operational_qualification": "EXTERNAL_ROOT_REQUIRED",
    }
    failure = None
    created_output = False
    try:
        claim_output(output, d["policy"]["output_identity"], manifest)
        created_output = True
        runner.append_progress(
            output, {"event": "start", "action_id": d["policy"]["action_id"]}, first=True
        )
        bound(d["policy_record"])
        verify_source(d["component"])
        runner.verify_restart_artifacts(d["restart"])
        budget.claim()
        with backend.session(d, output, budget) as handle:
            backend.load(handle, d, output)
            result["parent_measures"] = backend.measures(handle, d)
            runner.verify_restart_artifacts(d["restart"])
            observed_transfer = backend.remesh(handle, d)
            result["remesh"] = {
                **(observed_transfer or {}),
                "field_transfer": d["policy"]["transfer"],
                "possible_internal_linear_or_projection_work": True,
                "internal_linear_or_projection_counts": None,
                "same_template_and_case": True,
            }
            result["polish"] = backend.polish(handle, d)
            values = backend.measures(handle, d)
            result["pre_checkpoint_measures"] = values
            checkpoint = backend.checkpoint(handle, d, output, budget)
            result["candidate_checkpoint"] = checkpoint
            result["candidate_measures"] = backend.measures(handle, d)
        packet_path = output / checkpoint["resume_packet"]
        candidate = runner.validate_restart(
            packet_path,
            d["case"],
            d["policy"]["case"]["sha256"],
            component=d["component"],
            environment=d["environment"],
            azimuthal_stability=False,
        )
        if candidate["stage"] != {
            **d["restart"]["stage"],
            "bc_mode": candidate["stage"]["bc_mode"],
        }:
            raise Refusal("candidate changed completed kind, Bond index or forcing")
        cold = output / "cold"
        cold.mkdir(mode=0o700)
        exclusive(
            cold / "run-manifest.json",
            {
                "schema": SCHEMA + "/cold-session",
                "action_id": d["policy"]["action_id"],
                "parent_manifest": {
                    "path": str(output / "run-manifest.json"),
                    "sha256": digest(output / "run-manifest.json"),
                },
                "candidate_packet": {"path": str(packet_path), "sha256": digest(packet_path)},
            },
        )
        runner.append_progress(
            cold,
            {"event": "start", "action_id": d["policy"]["action_id"], "session": "cold"},
            first=True,
        )
        cold_d = {**d, "restart": candidate}
        with backend.session(cold_d, cold, budget) as handle:
            backend.load(handle, cold_d, cold)
            cold_values = backend.measures(handle, cold_d)
        if cold_values != result["candidate_measures"]:
            raise Refusal("fresh cold state does not reproduce the candidate measures/shape")
        for record in (d["policy"]["case"], d["policy"]["packet"], d["policy"]["summary"]):
            bound(record)
        runner.verify_restart_artifacts(d["restart"])
        verify_source(d["component"])
        check_time(d["policy"]["not_after_utc"])
        check_time(d["grant"]["not_after_utc"])
        check_time(admission["not_after_utc"])
        stage = d["restart"]["stage"]
        result.update(
            status="phase_completed",
            scientific_status="phase_checks_passed",
            phase_completion_reached=True,
            problem="finite_gas_bubble",
            azimuthal_stability=False,
            bond=stage["bond"],
            ca_in=stage["ca_in"],
            corner_refinement_active=True,
            corner_lineage=d["corner_lineage"],
            original_parent_immutable=True,
            fresh_cold_verified=True,
            **result["candidate_measures"],
            stationary_phase={
                "stop_after_bond_index": stage["bond_index"],
                "attained_bond": stage["bond"],
                "case_target_bond": d["case"]["physics"]["bond"],
                "case_target_reached": False,
                "verified_checkpoint": checkpoint,
            },
        )
        corner.validate_qualified_summary(result, d["case"], candidate)
    except BaseException as error:
        failure = error
        try:
            budget.record_failure(error)
        except BaseException as evidence_error:  # noqa: BLE001 - preserve the primary failure.
            error.add_note("ledger failure receipt unavailable: " + repr(evidence_error))
        result.update(
            status="failed",
            scientific_status="unqualified",
            phase_completion_reached=False,
            error=type(error).__name__ + ": " + str(error),
        )
        raise
    finally:
        result["debits"] = budget.receipt()
        if created_output:
            try:
                exclusive(output / "summary.json", result)
            except BaseException as evidence_error:
                if failure is None:
                    budget.record_failure(evidence_error)
                    raise
                failure.add_note("output failure receipt unavailable: " + repr(evidence_error))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?")
    parser.add_argument("--out")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--policy-sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--admission")
    parser.add_argument("--admission-sha256")
    args = parser.parse_args(argv)
    try:
        if args.check and (args.admission or args.admission_sha256):
            raise Refusal("metadata check does not accept native admission")
        if args.execute and not (args.admission and args.admission_sha256):
            raise Refusal("execution requires separately bound operational admission")
        if args.execute and (args.case is None or args.out is None):
            raise Refusal("execution requires a real case selector and --out")
        if (args.case is None) != (args.out is None):
            raise Refusal("case and output selectors must be supplied together")
        declaration = admit({"path": args.policy, "sha256": args.policy_sha256})
        if args.case is not None and (
            str(canonical(args.case)) != declaration["policy"]["case"]["path"]
            or args.case != declaration["policy"]["case"]["path"]
            or args.out != declaration["policy"]["output"]
            or str(canonical(args.out, exists=False)) != args.out
        ):
            raise Refusal("CLI case/output selectors differ from immutable policy")
        if args.check:
            print(
                json.dumps(
                    {
                        "status": "metadata_checked",
                        "native_authorised": False,
                        "operational_admission_proved": False,
                        "action_id": declaration["policy"]["action_id"],
                    }
                )
            )
            return 0
        execute(declaration, {"path": args.admission, "sha256": args.admission_sha256})
        return 0
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(type(error).__name__ + ": " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
