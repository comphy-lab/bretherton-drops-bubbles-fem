"""Metadata entry/result checks for one immutable static port capture.

This module starts no process and imports no solver. Root evidence is bound and
checked for consistency, never authenticated as live capacity/process evidence.
The complete producer envelope stays untouched at its recorded path and hash.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path

METRICS = ("stationary_residual_linf", "lower_pressure_rms", "lower_flux", "upper_flux",
           "gas_volume", "surface_volume", "frame_speed")
CHECKS = ("stationary", "lower_static_pressure", "flux", "volume", "volume_integrals")
NONCLAIMS = [
    "Original-process Python lifecycle equivalence is unestablished; documented load normalization is separate.",
    "Parent-versus-loaded full serialized history/process equivalence is unestablished; run-statement metadata may normalize on load.",
    "No qualified restart packet, dynamic/fold certificate or original-full-state equivalence is emitted.",
]
CLAIMS = {"metadata_only": True, "native_admitted": False,
          "root_evidence_authenticated": False, "live_resource_process_attestation": False,
          "native_import_or_load_verified": False, "physics_or_continuum_certificate": False,
          "branch_or_dynamic_certificate": False, "physical_field_interpretation": False}


class ContractRefusal(ValueError):
    """Metadata cannot support the required bounded correspondence."""


def _require(predicate, message):
    if not predicate:
        raise ContractRefusal(message)


def _path(value):
    _require(isinstance(value, str) and Path(value).is_absolute(), "explicit absolute path required")
    path = Path(value)
    _require(not path.is_symlink() and not any(p.is_symlink() for p in path.parents), "symlink path refused: " + value)
    _require(str(path.resolve()) == value, "canonical path required: " + value)
    return path


def _facts(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return {"path": str(path), "present": False}
    return {"path": str(path), "present": True, "regular": stat.S_ISREG(info.st_mode),
            "directory": stat.S_ISDIR(info.st_mode), "symlink": stat.S_ISLNK(info.st_mode),
            "uid": info.st_uid, "device": info.st_dev, "inode": info.st_ino,
            "bytes": info.st_size, "mtime_ns": info.st_mtime_ns}


def _read(path, *, uid=None):
    path = _path(str(path))
    facts = _facts(path)
    _require(facts.get("regular") is True, "regular file unavailable: " + str(path))
    _require(uid is None or facts["uid"] == uid, "artifact owner differs: " + str(path))
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        current = os.fstat(stream.fileno())
        _require((current.st_dev, current.st_ino, current.st_uid) ==
                 (facts["device"], facts["inode"], facts["uid"]), "file identity changed while opening")
        raw = stream.read()
    _require(_facts(path) == facts, "file identity/size changed while reading")
    return raw, {**facts, "sha256": hashlib.sha256(raw).hexdigest(), "full_raw_retained_in_place": True}


def _bound(record, *, parse=False, uid=None):
    _require(isinstance(record, dict) and isinstance(record.get("sha256"), str)
             and len(record["sha256"]) == 64, "SHA-bound file record required")
    raw, actual = _read(_path(record.get("path")), uid=uid)
    _require(actual["sha256"] == record["sha256"], "immutable input hash changed: " + record["path"])
    return (_json_object(raw) if parse else actual)


def _number(value):
    _require(type(value) in (int, float) and math.isfinite(value), "finite scalar required")
    return value


def _json_object(raw):
    def number(text):
        value = float(text)
        _require(math.isfinite(value), "nonfinite JSON number refused")
        return value
    def integer(text):
        value = int(text)
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        _require(finite, "oversized JSON integer refused")
        return value
    def constant(text):
        raise ContractRefusal("nonfinite JSON constant refused: " + text)
    value = json.loads(raw, parse_float=number, parse_int=integer, parse_constant=constant)
    _require(isinstance(value, dict), "JSON object required")
    return value


def _boundary_hints(records):
    """Unverified paths constrain diagnostic writes only; never admit their bytes."""
    pending, seen, excluded = [(record, 0) for record in records], set(), {str(Path(__file__).resolve().parents[1])}
    outputs, sources = set(), set()
    while pending:
        record, depth = pending.pop()
        if not isinstance(record, dict) or depth > 2:
            continue
        name = record.get("path")
        if not isinstance(name, str) or name in seen:
            continue
        seen.add(name)
        try:
            value = _json_object(_read(_path(name))[0])  # Explicitly ignores digest for refusal-boundary hints only.
            admission = value.get("admission", value)
            exporter = admission.get("exporter", {}) if isinstance(admission, dict) else {}
            source = exporter.get("path") if isinstance(exporter, dict) else None
            if isinstance(source, str) and Path(source).is_absolute():
                sources.add(str(Path(source).resolve().parents[1]))
            identity = value.get("run_identity", {})
            for candidate in (value.get("output"), identity.get("output") if isinstance(identity, dict) else None):
                if isinstance(candidate, str) and Path(candidate).is_absolute():
                    resolved = Path(candidate).resolve()
                    outputs.add(str(resolved))
                    excluded.add(str(resolved.parent))
            if (isinstance(identity, dict) and isinstance(identity.get("attempt_directory"), str)
                    and Path(identity["attempt_directory"]).is_absolute()):
                excluded.add(str(Path(identity["attempt_directory"]).resolve()))
            bindings = value.get("bindings", {})
            if isinstance(bindings, dict):
                pending.extend((child, depth + 1) for child in bindings.values())
        except (ValueError, OSError, KeyError, TypeError, AttributeError, ArithmeticError, RecursionError):
            continue
    return {"verified_for_admission": False, "unknown": not bool(outputs and sources),
            "excluded_candidates": sorted(excluded | outputs | sources),
            "role": "unverified diagnostic separation hints only; no authentication or operational claim"}


def _current_head(source):
    """Read this ordinary checkout's HEAD without invoking Git or a child."""
    git_dir = _path(str(source / ".git"))
    _require(git_dir.is_dir(), "ordinary checkout .git directory required")
    head = _read(git_dir / "HEAD")[0].decode("ascii").strip()
    if head.startswith("ref: "):
        reference = head[5:]
        _require(reference.startswith("refs/") and ".." not in Path(reference).parts, "invalid HEAD reference")
        path = git_dir / reference
        if path.exists():
            head = _read(path)[0].decode("ascii").strip()
        else:
            matches = [line.split()[0] for line in _read(git_dir / "packed-refs")[0].decode("ascii").splitlines()
                       if len(line.split()) == 2 and line.split()[1] == reference]
            _require(len(matches) == 1, "current HEAD reference unavailable")
            head = matches[0]
    _require(len(head) == 40 and all(value in "0123456789abcdef" for value in head), "full current HEAD required")
    return head


def _deadline(deadline, declaration, output, *, clock=True):
    _require(deadline.get("schema") == "herrada-static-port-deadline-v1", "deadline schema differs")
    expected = {"exporter": declaration["exporter"], "component": declaration["component"],
                "environment": declaration["environment"], "case": declaration["case_record"],
                "packet": declaration["packet"], "summary": declaration["summary"], "output": str(output)}
    _require(all(deadline.get(key) == value for key, value in expected.items()), "deadline binding differs")
    stop = datetime.fromisoformat(deadline["not_after_utc"])
    _require(stop.utcoffset() is not None and stop.utcoffset().total_seconds() == 0
             and (not clock or datetime.now(UTC) < stop), "deadline expired or not absolute UTC")


def _immutable(declaration, root):
    component, environment = declaration["component"], declaration["environment"]
    _require(component.get("clean") is True and component.get("status") == []
             and component.get("head") == component.get("commit") == declaration["exporter"]["commit"],
             "clean component/head/status claims differ")
    _require(root["component"] == component, "root component claim differs")
    source = _path(declaration["exporter"]["path"]).parents[1]
    _require(_current_head(source) == component["head"], "current source HEAD differs")
    _bound(declaration["exporter"])
    _require(bool(component["sources"]), "bound method-source inventory required")
    for name, record in component["sources"].items():
        relative = Path(name)
        _require(not relative.is_absolute() and ".." not in relative.parts, "source path escapes component")
        _require(record.get("committed_matches") is True and record.get("committed_sha256") == record.get("sha256"),
                 "method is not bound to committed bytes")
        _bound({"path": str(source / relative), "sha256": record["sha256"]})
    _require(root["checker"]["path"] == str(Path(__file__).resolve()), "checker source path differs")
    _bound(root["checker"])
    _require(environment.get("available") is True and not environment.get("error"), "environment claim unavailable")
    _require(environment["commit"] == environment["direct_url"]["vcs_info"]["commit_id"]
             and environment["direct_url"]["vcs_info"]["vcs"] == "git"
             and environment["url"] == environment["direct_url"]["url"], "environment source provenance differs")
    _bound(environment["native_core"])
    interpreter = root["interpreter"]
    recorded = environment["interpreter"]
    _require(interpreter["path"] == recorded["executable"] and
             interpreter["resolved_path"] == recorded["resolved_executable"], "interpreter identity differs")
    # A venv executable may legitimately be a symlink. Preserve its literal
    # path, bind its target bytes, and separately bind the venv configuration.
    _require(Path(interpreter["path"]).is_absolute() and
             str(Path(interpreter["path"]).resolve(strict=True)) == interpreter["resolved_path"],
             "interpreter target changed")
    _bound({"path": interpreter["resolved_path"], "sha256": interpreter["sha256"]})
    _require(interpreter["venv_config"]["path"] == str(Path(recorded["prefix"]) / "pyvenv.cfg"),
             "venv configuration path differs")
    _bound(interpreter["venv_config"])
    restart = declaration["restart"]
    _require(declaration["packet"] == restart["packet"], "CLI packet path/digest differs from restart.packet")
    case = _bound(declaration["case_record"], parse=True)
    _require(case == declaration["case"], "case metadata differs from bound case bytes")
    packet = _bound(declaration["packet"], parse=True)
    _require(packet["roundtrip"] == restart["roundtrip"] and packet["stage"] == restart["stage"],
             "packet producer metadata differs")
    for record in (restart["parent_manifest"], restart["state"], *restart["meshes"]):
        _bound(record)
    summary = _bound(declaration["summary"], parse=True)
    for name in METRICS:
        _require(name == "frame_speed" or name in summary, "summary scalar missing: " + name)
        expected = summary.get(name) if name in summary else packet["roundtrip"]["after"].get(name)
        _require(_number(expected) == _number(declaration["producer_scalars"][name]),
                 "bound producer scalar differs: " + name)
    if "frame_speed" in summary and "frame_speed" in packet["roundtrip"]["after"]:
        _require(summary["frame_speed"] == packet["roundtrip"]["after"]["frame_speed"], "packet/summary speed differs")
    _require(declaration["nonclaims"] == NONCLAIMS, "producer nonclaims changed")


def _context(bindings, *, absent, clock=True):
    metadata = _bound(bindings["metadata"], parse=True)
    _require(metadata.get("status") == "metadata_checked", "exporter --check metadata required")
    declaration = metadata["admission"]
    _require(declaration.get("schema") == "herrada-qualified-port-admission-v1", "admission schema differs")
    root = _bound(bindings["root_evidence"], parse=True)
    _require(root.get("schema") == "herrada-static-port-root-evidence-v1", "root evidence schema differs")
    identity, reservation = root["run_identity"], root["reservation"]
    output = _path(identity["output"])
    attempt = _path(identity["attempt_directory"])
    _require(attempt.is_dir() and output.is_relative_to(attempt) and output != attempt, "output must be inside owned attempt")
    _require(type(identity["uid"]) is int and identity["uid"] == os.getuid(), "run owner differs from checker user")
    _require(_facts(attempt)["uid"] == identity["uid"], "attempt owner differs")
    _require(reservation.get("schema") == "research-compute-reservation-v1", "normalised reservation evidence required")
    for name in ("project", "simulation", "reservation_id", "generation_id", "cpus"):
        _require(identity.get(name) == reservation.get(name) and identity.get(name) is not None,
                 "root run/reservation claim differs: " + name)
    cpus = identity["cpus"]
    _require(isinstance(cpus, list) and bool(cpus) and all(type(cpu) is int and cpu >= 0 for cpu in cpus)
             and len(set(cpus)) == len(cpus), "normalised CPU claim is invalid; no live capacity attested")
    _require(isinstance(identity.get("unit"), str) and bool(identity["unit"]), "root unit identity required")
    deadline = _bound(bindings["deadline"], parse=True)
    _deadline(deadline, declaration, output, clock=clock)
    expected_argv = [declaration["environment"]["interpreter"]["executable"], declaration["exporter"]["path"],
        declaration["case_record"]["path"], "--out", str(output), "--parent", declaration["packet"]["path"],
        "--parent-sha256", declaration["packet"]["sha256"], "--summary", declaration["summary"]["path"],
        "--summary-sha256", declaration["summary"]["sha256"], "--deadline", bindings["deadline"]["path"],
        "--deadline-sha256", bindings["deadline"]["sha256"]]
    _require(identity["capture_argv"] == expected_argv, "root capture argv differs from exact bound entrypoint")
    _immutable(declaration, root)
    if absent:
        _require(not output.exists() and not output.is_symlink(), "exporter output must be absent at entry")
    _deadline(deadline, declaration, output, clock=clock)
    return declaration, root, deadline, output


def _report(mode):
    return {"schema": "herrada-static-port-contract-report-v1", "mode": mode,
            "metadata_pass": False, "claims": dict(CLAIMS), "failures": [],
            "independent_root_obligations": ["live clean Git/reservation authority", "process/unit/cgroup identity and affinity",
                "native import/load evidence", "absolute wall-stop enforcement", "terminal process and output custody"]}


def _failure(report, message):
    report["failures"].append(message)
    report["first_failure"] = report["failures"][0]


def check_entry(metadata_record, deadline_record, root_evidence_record):
    """Return entry metadata correspondence; never create the exporter output."""
    report = _report("entry")
    report["bindings"] = {"metadata": metadata_record, "deadline": deadline_record, "root_evidence": root_evidence_record}
    report["report_boundary_hints"] = _boundary_hints(list(report["bindings"].values()))
    try:
        declaration, root, _, output = _context(report["bindings"], absent=True)
        report.update(admission=declaration, output=str(output), expected_uid=root["run_identity"]["uid"], metadata_pass=True)
    except (ValueError, OSError, KeyError, TypeError, AttributeError, ArithmeticError, RecursionError) as error:
        _failure(report, repr(error))
    return report


def _capture(envelope, entry, declaration, root, deadline_record, output):
    _require(envelope.get("schema") == "herrada-static-port-capture-v1" and
             envelope.get("status") == "static_capture_verified", "capture producer schema/status differs")
    _require(envelope["admission"] == declaration == entry["admission"], "capture admission differs")
    _require(envelope["deadline"] == deadline_record, "capture deadline record differs")
    _require(envelope["zero_operation_attempts"] == [] and envelope["problem_context_exit_verified"] is True,
             "operation/context-exit predicate failed")
    _require(envelope["nonclaims"] == declaration["nonclaims"] == NONCLAIMS, "capture nonclaims changed")
    capture = envelope["capture"]
    _require(capture["native_state_preservation_certified"] is False, "unsupported native certificate claim")
    state = capture["loaded_state_preservation"]
    _require(state["verified"] is True and state["restored"] is True and
             state["temporary_identity_anchors_released"] is True, "loaded-state preservation/restoration not established")
    _require(state["original_process_lifecycle_equivalence"] == "UNESTABLISHED NONCLAIM", "original-process nonclaim changed")
    baseline, parent = state["baseline"], declaration["restart"]["roundtrip"]["after"]
    for name in ("free_dofs", "positional_dof_mask", "pinned_values_with_positions"):
        _require(baseline["arrays"][name] == parent["arrays"][name], "changed static array: " + name)
    for name in ("layout", "parameters", "bc_cache_marker", "time"):
        _require(baseline[name] == parent[name], "changed static field: " + name)
    stage = declaration["restart"]["stage"]
    _require(baseline["parameters"] == {"Ca_in": stage["ca_in"], "Bo": stage["bond"]}
             and baseline["bc_cache_marker"] == stage["bc_mode"], "static forcing/BC differs from bound stage")
    _require(baseline["case"] == declaration["case"] and baseline["template"]["corner_refinement_active"] is True
             and baseline["template"]["declared_corner_refinement_active"] is True
             and baseline["template"]["type"] == declaration["case"]["mesh"]["template"], "case/q4 template changed")
    _require(state["observed_load_flags"] == baseline["python_flags"] and
             state["snapshot_sha256"] == baseline["serialized_state"]["sha256"], "loaded flags/snapshot binding changed")
    correspondence = capture["static_parent_correspondence"]
    _require(correspondence["static_current_arrays_layout_forcing_bc_time_case_q4"] == "verified"
             and correspondence["parent_full_history_process_equivalence"] == "UNESTABLISHED NONCLAIM"
             and correspondence["payload_comparison_role"] == "diagnostic only; no parent full-history/process equivalence gate",
             "static correspondence or full-history nonclaim changed")
    first, last = capture["native_producer_integrals_before"], capture["native_producer_integrals_after"]
    for values in (first, last):
        _require(all(_number(values[name]) == declaration["producer_scalars"][name] for name in METRICS),
                 "producer scalar reproduction differs")
        _require(all(values["checks"].get(name) is True for name in CHECKS), "producer five-gate report failed")
    for name in ("lower_port_area", "lower_pressure_squared_integral"):
        _require(_number(first[name]) == _number(last[name]), "raw integral changed: " + name)
    _require(first["lower_port_area"] > 0 and first["lower_pressure_squared_integral"] >= 0, "invalid raw integral")
    owned, restart, uid = envelope["owned_inputs"], declaration["restart"], root["run_identity"]["uid"]
    originals, copies = [restart["state"], *restart["meshes"]], [owned["state"], *owned["meshes"]]
    _require(len(originals) == len(copies), "owned mesh count differs")
    for index, (original, copied) in enumerate(zip(originals, copies, strict=True)):
        expected = output / "owned-inputs" / ("state.dump" if index == 0 else f"mesh-{index:04d}.msh")
        _require(copied["path"] == str(expected) and copied["sha256"] == original["sha256"], "owned input binding differs")
        _bound(copied, uid=uid)
    expected_exchange = {record["stored_path"]: copy["path"] for record, copy in zip(restart["meshes"], owned["meshes"], strict=True)}
    _require(owned["mesh_exchange"] == expected_exchange, "owned mesh exchange differs")


def check_result(entry_record, exit_code):
    """Inspect actual capture/failure availability; non-success proves no restoration."""
    report = _report("result")
    report.update(entry_record=entry_record, observed_exit_code=exit_code, restoration="UNESTABLISHED")
    report["report_boundary_hints"] = _boundary_hints([entry_record])
    if type(exit_code) is not int or exit_code != 0:
        _failure(report, "observed capture exit is nonzero or unavailable")
    try:
        entry = _bound(entry_record, parse=True)
        _require(entry.get("schema") == report["schema"] and entry.get("mode") == "entry"
                 and entry.get("metadata_pass") is True and entry.get("claims") == CLAIMS, "qualified entry metadata report required")
        # Retain actual availability even when the later immutable-input check
        # refuses. No producer content is read before context/ownership checks.
        output = _path(entry["output"])
        report["output"] = str(output)
        report["artifacts"] = {name: _facts(output / name) for name in ("capture.json", "failure.json")}
        declaration, root, _, output = _context(entry["bindings"], absent=False, clock=False)
        _require(entry["admission"] == declaration and entry["output"] == str(output)
                 and entry["expected_uid"] == root["run_identity"]["uid"], "entry report context differs")
        uid = root["run_identity"]["uid"]
        _bound(entry_record, uid=uid)
        _require(_facts(output).get("directory") is True and _facts(output).get("uid") == uid, "owned exporter output unavailable")
        present = [name for name, facts in report["artifacts"].items() if facts["present"]]
        if len(present) > 1:
            report["raw_envelopes"] = {}
            for name in present:
                try:
                    report["raw_envelopes"][name] = _read(output / name, uid=uid)[1]
                except (ValueError, OSError) as error:
                    _failure(report, repr(error))
        _require(len(present) == 1, "absent or ambiguous capture/failure artifacts")
        name = present[0]
        raw, record = _read(output / name, uid=uid)
        report["raw_envelope"] = record  # Full original bytes remain untouched; no field data is rewritten.
        envelope = _json_object(raw)
        if name == "failure.json":
            _require(envelope.get("schema") == "herrada-static-port-failure-v1", "foreign failure schema")
            report["producer_failure"] = envelope
            raise ContractRefusal("producer reported failure; restoration not inferred")
        _capture(envelope, entry, declaration, root, entry["bindings"]["deadline"], output)
        final_declaration, final_root, final_deadline, _ = _context(entry["bindings"], absent=False, clock=False)
        _require(final_declaration == declaration and final_root == root, "immutable context changed during result check")
        _require(_read(output / name, uid=uid)[1] == record, "capture envelope changed during result check")
        _deadline(final_deadline, declaration, output)
        report["metadata_pass"] = not report["failures"]
        if report["metadata_pass"]:
            report["restoration"] = "producer loaded-state report consistent; independent native/root checks still required"
    except (ValueError, OSError, KeyError, TypeError, AttributeError, ArithmeticError, RecursionError) as error:
        _failure(report, repr(error))
    return report


def write_report(path, report):
    """Write a separate fresh report, without creating any parent/output tree."""
    path = _path(str(path))
    _require(not path.is_relative_to(Path(__file__).resolve().parents[1]), "checker report must be outside source checkout")
    hints = report.get("report_boundary_hints", {})
    _require(hints.get("unknown") is False, "report boundary unknown; safe separation cannot be guaranteed")
    for candidate in hints["excluded_candidates"]:
        _require(not path.is_relative_to(Path(candidate)), "checker report must be separate from known source/attempt/output candidates")
    raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    identity = os.fstat(descriptor)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException as error:
        try:
            current = path.lstat()
            _require((current.st_dev, current.st_ino) == (identity.st_dev, identity.st_ino),
                     "incomplete report ownership changed; retained")
            path.unlink()
        except (ValueError, OSError) as cleanup:
            error.add_note("incomplete report cleanup failed: " + repr(cleanup))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    entry = sub.add_parser("entry")
    for name in ("metadata", "deadline", "root-evidence"):
        entry.add_argument("--" + name, required=True)
        entry.add_argument("--" + name + "-sha256", required=True)
    result = sub.add_parser("result")
    result.add_argument("--entry", required=True)
    result.add_argument("--entry-sha256", required=True)
    result.add_argument("--exit-code", required=True, type=int)
    for command in (entry, result):
        command.add_argument("--report", required=True)
    args = parser.parse_args(argv)
    try:
        if args.mode == "entry":
            records = [{"path": getattr(args, name), "sha256": getattr(args, name + "_sha256")}
                       for name in ("metadata", "deadline", "root_evidence")]
            report = check_entry(*records)
        else:
            report = check_result({"path": args.entry, "sha256": args.entry_sha256}, args.exit_code)
        write_report(args.report, report)
        print(json.dumps({"metadata_pass": report["metadata_pass"], "report": args.report,
                          "native_admitted": False}, allow_nan=False))
        return 0 if report["metadata_pass"] else 1
    except (ValueError, OSError, KeyError, TypeError, AttributeError, ArithmeticError, RecursionError) as error:
        if "report" in locals() and report.get("first_failure"):
            print("first check failure: " + report["first_failure"], file=sys.stderr)
        print("contract report unavailable: " + repr(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
