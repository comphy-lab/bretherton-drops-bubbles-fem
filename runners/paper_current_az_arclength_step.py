"""One bounded, runner-owned current-AZ sparse pseudo-arclength step.

This producer has its own schema. It grants no branch, fold, stability or
ordinary-consumer compatibility claim. Native internal matrix/factor/cache
identity is UNESTABLISHED. Visible state restoration and successful process
teardown are required; a serialized child carries physical state, not factors.
No import of this module imports pyoomph or a native extension.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import struct
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from runners import paper_current_az_ca_step as az

q = az.q
Refusal = q.Refusal
BASE = "4a36d8c67b09a937020beb90ae726b1ad3e6e197"
PIN = "a186e07e1a7ea6b74ecc4f3a3fc39cc763d41618"
SCHEMA = "herrada-current-az-owned-pseudoarc-v1"
KIND = "current_build_az_owned_sparse_pseudoarc_child"
DRIVER = "runners/paper_current_az_arclength_step.py"
PATHS = {DRIVER, "tests/test_paper_current_az_arclength_step.py",
         "tests/test_paper_current_az_arclength_step_execution.py"}
NONCLAIMS = dict(az.NONCLAIMS)
NONCLAIMS["native_internal_cache_identity_established"] = False
CACHE_CONTRACT = {"native_internal_matrix_factor_cache_identity": "UNESTABLISHED",
                  "successful_process_teardown_required": True,
                  "native_factor_reuse_after_restoration": False,
                  "native_continuation_buffers_used": False,
                  "serialized_child": "physical_state_not_native_cache_objects",
                  "physical_python_and_visible_process_restoration_required": True}
EXTRA_CAPS = {"predictor_entry", "corrector_entry", "residual_assembly", "jacobian_assembly",
              "parameter_probe", "sparse_border", "sparse_factor", "sparse_solve",
              "update_attempt", "parameter_assignment", "dof_assignment", "hook",
              "dof_read", "continuation_read", "invariant", "qualification", "codec",
              "storage_bytes", "input_bytes", "output_bytes", "postcheck", "correction_attempt",
              "custody_entries", "digest_items", "digest_bytes", "digest_buffer_bytes",
              "load_reset", "load_stationary_hook"}
CAPS = q.CAPS | EXTRA_CAPS
# Nested snapshots each own a distinct copy, including probes. Central load and
# post-restore sentinels each read two vectors and debit one invariant; the
# restored observation supplies the third invariant debit.
CLEANUP_MINIMA = {**az.CLEANUP_MINIMA, "continuation_read": 4, "dof_read": 1,
                  "invariant": 3, "signature_calls": 3, "snapshot": 3,
                  "coverage_calls": az.CLEANUP_MINIMA["coverage_calls"] + 2,
                  "load_reset": 1, "load_stationary_hook": 1}
SETTINGS_KEYS = {"ds", "orientation", "max_corrections", "arclength_tolerance",
                 "parameter_difference", "max_dofs", "max_jacobian_nnz", "max_border_nnz",
                 "max_history_values_per_pass"}
FORBIDDEN = tuple(dict.fromkeys((*q.FORBIDDEN, "_compute_arclength_tangent",
    "get_parameter_derivative", "_update_dof_vectors_for_continuation",
    "_update_param_info_for_continuation", "reset_arc_length_parameters",
    "_set_arc_length_parameter_derivative", "_set_arc_length_theta_sqr",
    "_set_arclength_parameter", "_set_dof_direction_arclength", "go_to_param",
    "_solve_with_adapt_recovery", "actions_before_stationary_solve")))


def finite(value, role, *, positive=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or (positive and value <= 0)):
        raise Refusal(role + " must be finite" + (" and positive" if positive else ""))
    return float(value)


def settings(value):
    value = q.shared.exact(value, SETTINGS_KEYS, "owned arclength settings")
    for key in ("ds", "arclength_tolerance", "parameter_difference"):
        finite(value[key], key, positive=True)
    if type(value["orientation"]) is not int or value["orientation"] not in (-1, 1):
        raise Refusal("orientation must declare +1 (previous to reference) or -1")
    if type(value["max_corrections"]) is not int or value["max_corrections"] < 0:
        raise Refusal("max_corrections must be a finite nonnegative integer")
    for key in ("max_dofs", "max_jacobian_nnz", "max_border_nnz", "max_history_values_per_pass"):
        if type(value[key]) is not int or value[key] <= 0:
            raise Refusal(key + " requires a finite positive integer")
    return copy.deepcopy(value)


def cleanup_minima(config):
    # The AZ decoder's existing reserve and the additional complete semantic
    # history pass are independent. Free DOFs do not bound pinned/elemental Data.
    cfg = settings(config)
    return {**CLEANUP_MINIMA, "storage_values": az.CLEANUP_MINIMA["storage_values"]
            + cfg["max_history_values_per_pass"]}


class Budget:
    """Monotone pre-call ledger, with independently protected nested rollback.

    The sink must durably append each event before returning in production.
    A failing sink spends the operation and makes the budget permanently fatal.
    There is no refund and no recovery from a forbidden entry.
    """
    def __init__(self, caps, cleanup_reserve, *, sink, boundary):
        q.shared.exact(caps, CAPS, "operation caps")
        q.shared.exact(cleanup_reserve, CAPS, "cleanup reserve")
        if any(type(v) is not int or v < 0 for v in caps.values()):
            raise Refusal("finite nonnegative operation caps required")
        if any(type(v) is not int or not 0 <= v <= caps[k]
               for k, v in cleanup_reserve.items()):
            raise Refusal("invalid rollback reserve")
        self.caps, self.reserve = dict(caps), dict(cleanup_reserve)
        self.used, self.events = dict.fromkeys(CAPS, 0), []
        self.sink, self.check = sink, boundary
        self.frames, self.fatal, self.denied = [], None, []
        self.cleanup_ledger_failures = []
        self.cleaning = False

    def boundary(self):
        self.check(self.cleaning)
        if not self.cleaning and (self.fatal or self.denied):
            raise Refusal("terminal ledger/forbidden-entry violation")

    def debit(self, operation, units=1):
        self.boundary()
        if operation not in CAPS or type(units) is not int or units < 0:
            raise Refusal("invalid debit")
        held = sum(f["remaining"][operation] for f in self.frames if not f["cleaning"])
        active = next((f for f in reversed(self.frames) if f["cleaning"]), None)
        available = self.caps[operation] - self.used[operation] - held
        if active is not None:
            available = min(available, active["remaining"][operation])
        if units > available:
            raise Refusal("operation cap exhausted before call: " + operation)
        self.used[operation] += units
        if active is not None:
            active["remaining"][operation] -= units
        event = {"sequence": len(self.events), "operation": operation,
                 "units": units, "used": self.used[operation], "before_call": True,
                 "cleanup": self.cleaning}
        self.events.append(event)
        try:
            self.sink(copy.deepcopy(event))
        except BaseException as error:
            if self.fatal is None:
                self.fatal = error
            if not self.cleaning:
                raise
            # The complete rollback was permanently reserved before mutation.
            # Keep its monotone in-memory debit even if the journal has failed;
            # a journal error must not prevent restoration of an owned parent.
            # The fatal error is re-raised before any result can escape.
            self.cleanup_ledger_failures.append(repr(error))
        self.boundary()

    def forbid(self, name):
        self.denied.append(name)
        raise Refusal("forbidden owned-pseudoarc route: " + name)

    @contextmanager
    def protect_cleanup(self):
        self.boundary()
        held = {k: sum(f["remaining"][k] for f in self.frames) for k in CAPS}
        if any(self.caps[k] - self.used[k] - held[k] < self.reserve[k] for k in CAPS):
            raise Refusal("complete independent rollback reserve unavailable")
        frame = {"remaining": dict(self.reserve), "cleaning": False}
        self.frames.append(frame)
        try:
            yield
        finally:
            if not self.frames or self.frames[-1] is not frame:
                raise Refusal("rollback reservation stack corrupted")
            self.frames.pop()

    @contextmanager
    def cleanup(self):
        if not self.frames or self.frames[-1]["cleaning"]:
            raise Refusal("cleanup without its own protected reservation")
        frame = self.frames[-1]
        old, self.cleaning, frame["cleaning"] = self.cleaning, True, True
        try:
            yield
        finally:
            frame["cleaning"], self.cleaning = False, old

    def audit(self):
        self.boundary()
        return {"used": dict(self.used), "events": copy.deepcopy(self.events),
                "whole_allowance_spent": True, "refunds": False,
                "forbidden_entries": list(self.denied)}


@dataclass
class Progress:
    attempted_corrections: int = 0
    completed_corrections: int = 0
    parameter_writes_completed: int = 0
    dof_writes_completed: int = 0
    completed_postchecks: int = 0
    completed_probe_postchecks: int = 0
    accepted_steps: int = 0
    update_status: str = "NOT_STARTED"
    entries: list = field(default_factory=list)


def vector(value, n=None):
    import numpy as np
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or result.size == 0 or (n is not None and result.size != n):
        raise Refusal("invalid complete equation vector")
    if not np.isfinite(result).all():
        raise Refusal("nonfinite equation vector")
    return result.copy()


def tangent(previous_u, previous_p, reference_u, reference_p, orientation):
    import numpy as np
    u0 = vector(reference_u)
    delta = u0 - vector(previous_u, u0.size)
    dp = finite(reference_p, "reference Ca") - finite(previous_p, "previous Ca")
    if dp == 0:
        raise Refusal("input states must differ in imposed Ca")
    if type(orientation) is not int or orientation not in (-1, 1):
        raise Refusal("undeclared secant orientation")
    length = math.sqrt(float(np.dot(delta, delta)) / u0.size + dp * dp)
    if not math.isfinite(length) or length <= 0:
        raise Refusal("degenerate secant")
    return orientation * delta / length, orientation * dp / length


def sparse_correction(jacobian, fp, tu, tp, residual, constraint, budget, limits):
    """Solve the full sparse border; J may be singular and tp may be zero."""
    import numpy as np
    from scipy import sparse
    from scipy.sparse.linalg import splu
    r, tu = vector(residual), vector(tu)
    n = r.size
    fp = vector(fp, n)
    if (tu.size != n or n > limits["max_dofs"] or not sparse.issparse(jacobian)
            or jacobian.shape != (n, n) or jacobian.nnz > limits["max_jacobian_nnz"]):
        raise Refusal("full sparse Jacobian dimensions or declared allocation limits differ")
    if not np.isfinite(jacobian.data).all():
        raise Refusal("nonfinite sparse Jacobian")
    tp, constraint = finite(tp, "parameter tangent"), finite(constraint, "constraint")
    # Upper bound before border allocation; includes zero entries conservatively.
    if jacobian.nnz + 2 * n + 1 > limits["max_border_nnz"]:
        raise Refusal("border allocation exceeds declared sparse limit")
    budget.debit("sparse_border")
    border = sparse.bmat([[jacobian, sparse.csc_matrix(fp.reshape(n, 1))],
                          [sparse.csc_matrix((tu / n).reshape(1, n)),
                           sparse.csc_matrix([[tp]])]], format="csc")
    budget.debit("sparse_factor")
    factor = splu(border)
    budget.debit("sparse_solve")
    answer = vector(factor.solve(-np.concatenate((r, [constraint]))), n + 1)
    return answer[:-1], float(answer[-1])


@contextmanager
def guarded(problem_type, backend, *, load_origins=None):
    """Permit only the pinned reader's two load-internal housekeeping calls.

    Origins are captured before native_guards wraps the state reader. All other
    calls, including swallowed denials and parked continuation, stay terminal.
    """
    active = None

    def housekeeping(problem, *args, _name, _original, **kwargs):
        caller = sys._getframe(2)  # Skip our forwarding method, not native/coverage frames.
        try:
            allowed = (active is not None and problem is active["problem"]
                       and problem is backend.problem and backend.mode == active["mode"]
                       and not args and not kwargs and _name not in active["attempted"]
                       and caller.f_locals.get("self") is problem)
            if allowed and _name == "reset_arc_length_parameters":
                state = caller.f_locals.get("state")
                allowed = (caller.f_code is load_origins["_define_state_file"].__code__
                           and state is not None and not state.save
                           and caller.f_locals.get("has_contidata") == 0)
            elif allowed:
                allowed = (caller.f_code is load_origins["_load_state"].__code__
                           and problem._last_bc_setting == "stationary")
        finally:
            del caller
        if not allowed:
            return backend.budget.forbid(_name)
        active["attempted"].add(_name)
        backend.budget.debit("load_reset" if _name == "reset_arc_length_parameters"
                             else "load_stationary_hook")
        return _original(problem)

    def scoped(original, name):
        def call(problem, *args, **kwargs):
            if args or kwargs:
                return backend.budget.forbid(name)
            return housekeeping(problem, _name=name, _original=original)
        return call

    def loaded(problem, *args, **kwargs):
        nonlocal active
        caller = sys._getframe(1)
        try:
            allowed = (active is None and backend.mode in {"load", "restore"}
                       and problem is backend.problem
                       and caller.f_code is load_origins["load_state"].__code__
                       and caller.f_locals.get("self") is problem)
        finally:
            del caller
        if not allowed:
            return backend.budget.forbid("_load_state")
        active = {"problem": problem, "mode": backend.mode, "attempted": set()}
        try:
            result = load_origins["_load_state"](problem, *args, **kwargs)
            backend.require_empty(problem)
            return result
        finally:
            active = None

    with ExitStack() as stack:
        if load_origins is not None:
            stack.enter_context(q.patched(problem_type, "_load_state", loaded))
        for name in FORBIDDEN:
            if hasattr(problem_type, name):
                def denied(*args, _name=name, **kwargs):
                    return backend.budget.forbid(_name)
                replacement = denied
                if load_origins is not None and name in {
                        "reset_arc_length_parameters", "actions_before_stationary_solve"}:
                    replacement = scoped(getattr(problem_type, name), name)
                stack.enter_context(q.patched(problem_type, name, replacement))
        try:
            yield
        finally:
            if backend.budget.denied and sys.exc_info()[0] is None:
                raise Refusal("forbidden route was attempted even though swallowed")


def empty_continuation(problem, budget):
    """Read only: refusal must precede snapshot, assignment or canonicalisation."""
    for name in ("get_arclength_dof_derivative_vector", "get_arclength_dof_current_vector"):
        budget.debit("continuation_read")
        if len(getattr(problem, name)()) != 0:
            raise Refusal("nonempty native continuation state is unsupported")
    if (problem.get_bifurcation_tracking_mode() != ""
            or getattr(problem, "_last_arclength_parameter", None) is not None
            or getattr(problem, "_solve_in_arclength_conti", None) is not None
            or getattr(problem, "_bifurcation_tracking_parameter_name", None) is not None):
        raise Refusal("parked, active or previously used continuation state is unsupported")


def transaction(backend, problem, budget, operation):
    """Use AZ's BaseException-safe snapshot/restore/release transaction.

    The sentinel precedes the AZ snapshot; native vectors are never initialised
    or canonicalised. Each nesting level reserves a complete independent restore.
    """
    backend.require_empty(problem)
    result = az.restored_call(backend, problem, budget, operation)
    if budget.fatal is not None:
        raise budget.fatal
    budget.boundary()
    value, evidence = result
    evidence["cache_contract"] = copy.deepcopy(CACHE_CONTRACT)
    return value, evidence


def parameter_probe(backend, problem, budget, residual, h, progress=None):
    """Ordinary residual finite difference, restoring a complete iterate in finally."""
    budget.debit("parameter_probe")
    before = backend.observe(problem)
    p = finite(before["p"], "iterate Ca")
    h = finite(h, "parameter difference", positive=True)
    if not math.isfinite(p + h) or p + h == p:
        raise Refusal("finite difference is not representable at this Ca")
    entry = {"role": "parameter_probe", "parameter": "NOT_ATTEMPTED", "dofs": "NOT_APPLICABLE",
             "postcheck": False, "restoration": "NOT_COMPLETED"}
    if progress is not None:
        progress.entries.append(entry)
        progress.update_status = "PROBE_PARTIAL_OR_INTERRUPTED"

    def probe():
        budget.debit("parameter_assignment")
        entry["parameter"] = "ATTEMPTED_COMPLETION_UNVERIFIED"
        backend.write_parameter(problem, p + h)
        entry["parameter"] = "COMPLETED"
        if progress is not None:
            progress.parameter_writes_completed += 1
        budget.debit("hook")
        backend.parameter_hook(problem)
        backend.check_invariants(problem, before)
        shifted = backend.observe(problem)
        if shifted["u"] != before["u"] or shifted["p"] != p + h:
            raise Refusal("parameter probe hook changed fixed DOFs or requested parameter")
        budget.debit("residual_assembly")
        answer = vector(backend.residual(problem), len(residual))
        backend.check_invariants(problem, before)
        if backend.observe(problem) != shifted:
            raise Refusal("parameter probe residual changed its iterate")
        return answer

    perturbed, evidence = transaction(backend, problem, budget, probe)
    if evidence["full_current_process_restored"] is not True or backend.observe(problem) != before:
        raise Refusal("complete parameter-probe iterate restoration differs")
    entry.update(postcheck=True, restoration="COMPLETED")
    if progress is not None:
        progress.completed_probe_postchecks += 1
    return vector((perturbed - residual) / h, len(residual))


def write_update(backend, problem, budget, progress, u, p, *, role):
    """Record partial writes, including a setter which raises after mutation."""
    budget.debit("update_attempt")
    entry = {"role": role, "parameter": "NOT_ATTEMPTED", "dofs": "NOT_ATTEMPTED",
             "postcheck": False}
    progress.entries.append(entry)
    progress.update_status = "PARTIAL_OR_INTERRUPTED"
    before = backend.observe(problem)
    budget.debit("parameter_assignment")
    entry["parameter"] = "ATTEMPTED_COMPLETION_UNVERIFIED"
    backend.write_parameter(problem, finite(p, "updated Ca"))
    entry["parameter"] = "COMPLETED"
    progress.parameter_writes_completed += 1
    budget.debit("hook")
    backend.parameter_hook(problem)
    budget.debit("dof_assignment")
    entry["dofs"] = "ATTEMPTED_COMPLETION_UNVERIFIED"
    backend.write_dofs(problem, vector(u).tolist())
    entry["dofs"] = "COMPLETED"
    progress.dof_writes_completed += 1
    budget.debit("hook")
    backend.update_hook(problem)
    budget.debit("postcheck")
    backend.check_invariants(problem, before)
    observed = backend.observe(problem)
    if observed["p"] != p or observed["u"] != list(u):
        raise Refusal("post-hook parameter or complete DOFs differ from simultaneous update")
    entry["postcheck"] = True
    progress.completed_postchecks += 1
    progress.update_status = "COMPLETED"


def correct(backend, problem, budget, previous, reference, config, *, progress=None,
            tangent_override=None):
    """Exactly one predictor and at most K simultaneous bordered corrections.

    tangent_override is an internal kernel-test seam, never a policy control.
    A public producer always derives its tangent from the two qualified inputs.
    """
    import numpy as np
    cfg = settings(config)
    progress = Progress() if progress is None else progress
    if (any(getattr(progress, k) for k in ("attempted_corrections", "completed_corrections",
            "parameter_writes_completed", "dof_writes_completed", "completed_postchecks",
            "completed_probe_postchecks", "accepted_steps")) or progress.entries
            or progress.update_status != "NOT_STARTED"):
        raise Refusal("a predictor-corrector entry requires fresh owned progress")
    backend.require_empty(problem)
    if backend.observe(problem) != reference:
        raise Refusal("live reference is not the qualified reference state")
    u0, p0 = vector(reference["u"]), finite(reference["p"], "reference Ca")
    if u0.size > cfg["max_dofs"]:
        raise Refusal("reference exceeds declared DOF bound")
    tu, tp = tangent(previous["u"], previous["p"], u0, p0, cfg["orientation"])
    if tangent_override is not None:
        tu, tp = vector(tangent_override[0], u0.size), finite(tangent_override[1], "tp")
        if abs(float(np.dot(tu, tu)) / u0.size + tp * tp - 1) > 1e-12:
            raise Refusal("test tangent is not normalised")
    budget.debit("predictor_entry")
    write_update(backend, problem, budget, progress, u0 + cfg["ds"] * tu,
                 p0 + cfg["ds"] * tp, role="predictor")
    budget.debit("corrector_entry")
    while True:
        before = backend.observe(problem)
        u, p = vector(before["u"], u0.size), finite(before["p"], "iterate Ca")
        budget.debit("residual_assembly")
        residual = vector(backend.residual(problem), u0.size)
        backend.check_invariants(problem, before)
        if backend.observe(problem) != before:
            raise Refusal("residual assembly changed its iterate")
        constraint = float(np.dot(tu, u - u0)) / u0.size + tp * (p - p0) - cfg["ds"]
        if (max(abs(residual)) <= 1e-8 and abs(constraint) <= cfg["arclength_tolerance"]):
            progress.update_status = "ALGEBRAICALLY_CONVERGED"
            return {"u": u.tolist(), "p": p, "constraint": constraint,
                    "residual_linf": float(max(abs(residual))),
                    "tangent": {"u": tu.tolist(), "p": tp,
                                "normalisation": "dot(tu,tu)/N+tp^2=1",
                                "orientation": cfg["orientation"]},
                    "reference": copy.deepcopy(reference), "suggested_ds": cfg["ds"],
                    "automatic_retry": False, "progress": progress}
        # K+1 is refused before J, probing, factorisation, or a write.
        if progress.attempted_corrections >= cfg["max_corrections"]:
            raise Refusal("bounded corrector exhausted; no retry or adaptation")
        budget.debit("correction_attempt")
        progress.attempted_corrections += 1
        budget.debit("jacobian_assembly")
        assembled_residual, jacobian = backend.jacobian(problem)
        assembled_residual = vector(assembled_residual, u0.size)
        if not np.array_equal(assembled_residual, residual):
            raise Refusal("ordinary residual and Jacobian residual differ")
        backend.check_invariants(problem, before)
        if backend.observe(problem) != before:
            raise Refusal("Jacobian assembly changed its iterate")
        fp = parameter_probe(backend, problem, budget, residual, cfg["parameter_difference"], progress)
        du, dp = sparse_correction(jacobian, fp, tu, tp, residual, constraint, budget, cfg)
        write_update(backend, problem, budget, progress, u + du, p + dp, role="correction")
        progress.completed_corrections += 1


def compatible_inputs(previous, reference):
    """Qualified metadata and exact equation order; only Ca and current fields differ."""
    q.model.validate_case(previous["case"])
    q.model.validate_case(reference["case"])
    if previous["case"]["case_id"] == reference["case"]["case_id"]:
        raise Refusal("two distinct input case identities are required")
    expected = copy.deepcopy(previous["case"])
    expected["case_id"] = reference["case"]["case_id"]
    expected["physics"]["ca_in"] = reference["case"]["physics"]["ca_in"]
    if expected != reference["case"]:
        raise Refusal("input cases differ beyond Ca and their identity")
    if previous["case"]["physics"]["ca_in"] == reference["case"]["physics"]["ca_in"]:
        raise Refusal("two distinct input Ca values are required")
    for key in ("layout", "actual_pins", "positional_dof_mask", "topology", "model"):
        if key not in previous or previous[key] != reference.get(key):
            raise Refusal("input model/topology/order/pins mismatch: " + key)


def child_case_for(previous, reference, solved_ca, action_id, provenance):
    """Bind a distinct case identity to the action, solved Ca and both parents."""
    q.shared.identifier(action_id)
    q.shared.exact(provenance, {"previous", "reference"}, "child identity provenance")
    for record in provenance.values():
        q.shared.exact(record, {"path", "sha256"}, "child identity parent record")
        if not isinstance(record["path"], str) or not q.sha(record["sha256"]):
            raise Refusal("invalid child identity parent record")
    ca = finite(solved_ca, "solved child Ca")
    binding = {"format": SCHEMA + "/case-identity-v1", "action_id": action_id,
               "ca_float64_hex": ca.hex(), "parents": provenance,
               "input_case_ids": [previous["case_id"], reference["case_id"]]}
    digest = hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":"),
                                      allow_nan=False).encode()).hexdigest()
    child = copy.deepcopy(reference)
    child["physics"]["ca_in"] = ca
    child["case_id"] = "owned-pseudoarc-" + digest
    for parent in (previous, reference):
        az.ca.validate_child_case(parent, child)
    return child


def compact_arclength(solved, budget):
    """Hash publication fields without serialising or duplicating full histories.

    Vector hashes are SHA-256 over consecutive little-endian IEEE float64 bytes.
    Reference trees use typed, length-prefixed nodes (v1): n, b, i<int64>,
    f<float64>, s<uint64 character count><UTF-8>, l<uint64 length>, and
    d<uint64 length><sorted string keys and values>. Tuples have list semantics.
    Work/byte upper bounds are predebited once per descriptor; the largest
    encoding buffer is a 512-character UTF-8 chunk, at most 2048 bytes.
    Exact restoration continues to compare the complete internal observations.
    Only the versioned physical reference projection is published; process
    identities remain internal restoration evidence.
    """
    def vector_digest(values):
        budget.debit("digest_items", len(values))
        budget.debit("digest_bytes", 8 * len(values))
        budget.debit("digest_buffer_bytes", 8)
        digest = hashlib.sha256()
        for value in values:
            digest.update(struct.pack("<d", finite(value, "published vector value")))
        return {"format": "sha256-float64-le-v1", "dtype": "<f8",
                "shape": [len(values)], "sha256": digest.hexdigest()}

    counts = {"items": 0, "sequences": 0, "mappings": 0, "float64_values": 0}
    def bound(value):
        counts["items"] += 1
        if value is None: return 1
        if type(value) is bool: return 2
        if type(value) is int:
            if not -(2**63) <= value < 2**63: raise Refusal("digest integer exceeds int64")
            return 9
        if type(value) is float:
            finite(value, "reference digest value")
            counts["float64_values"] += 1
            return 9
        if type(value) is str: return 9 + 4 * len(value)
        if isinstance(value, (list, tuple)):
            counts["sequences"] += 1
            return 9 + sum(bound(v) for v in value)
        if type(value) is dict and all(type(k) is str for k in value):
            counts["mappings"] += 1
            return 9 + sum(bound(k) + bound(v) for k, v in value.items())
        raise Refusal("unsupported reference digest node")

    full_reference = solved["reference"]
    semantic_reference = {"u": full_reference["u"], "p": full_reference["p"],
        "invariants": {key: full_reference["invariants"][key] for key in (
            "histories", "layout", "pins", "pinned", "mask", "time", "case_without_ca")}}
    byte_bound = bound(semantic_reference)
    budget.debit("digest_items", 2 * counts["items"])  # metadata and hash traversals
    budget.debit("digest_bytes", byte_bound)
    budget.debit("digest_buffer_bytes", 2048)
    digest = hashlib.sha256()
    def emit(value):
        if value is None: digest.update(b"n")
        elif type(value) is bool: digest.update(b"b1" if value else b"b0")
        elif type(value) is int: digest.update(b"i" + struct.pack("<q", value))
        elif type(value) is float: digest.update(b"f" + struct.pack("<d", value))
        elif type(value) is str:
            digest.update(b"s" + struct.pack("<Q", len(value)))
            for start in range(0, len(value), 512):
                digest.update(value[start:start+512].encode("utf-8"))
        elif isinstance(value, (list, tuple)):
            digest.update(b"l" + struct.pack("<Q", len(value)))
            for item in value: emit(item)
        else:
            digest.update(b"d" + struct.pack("<Q", len(value)))
            for key in sorted(value):
                emit(key); emit(value[key])
    emit(semantic_reference)
    reference = {"format": "sha256-reference-semantic-tree-f64le-v1", "shape": counts,
                 "sha256": digest.hexdigest()}
    return {"u": vector_digest(solved["u"]), "p": solved["p"],
            "constraint": solved["constraint"], "residual_linf": solved["residual_linf"],
            "tangent": {**{k: v for k, v in solved["tangent"].items() if k != "u"},
                        "u": vector_digest(solved["tangent"]["u"])},
            "reference": reference, "suggested_ds": solved["suggested_ds"],
            "automatic_retry": solved["automatic_retry"]}


def qualify(backend, problem, case, budget):
    budget.debit("qualification")
    before = backend.observe(problem)
    signature, values, checks = az.measured(backend, problem, case)
    budget.debit("postcheck")
    backend.check_invariants(problem, before)
    if backend.observe(problem) != before:
        raise Refusal("qualification changed the solved state")
    return {"state": signature, "measurements": values, "checks": checks}


def coverage_receipt(value):
    if (not isinstance(value, list) or len(value) != 2
            or {v.get("mesh") for v in value if isinstance(v, dict)} != {"gas", "liquid"}
            or any(not isinstance(v, dict) or v.get("encoded_record_coverage") is not True for v in value)):
        raise Refusal("both current bulk meshes require complete encoded coverage")
    return value


def compliance_receipt(backend, problem):
    evidence = backend.compliance(problem)
    signature = backend.signature(problem)
    constraints = evidence.get("constraints", {})
    if (evidence.get("current_declared_setup_and_reapplication") is not True
            or evidence.get("actual_pins") != signature.get("actual_pins")
            or not evidence.get("actual_pins")
            or constraints.get("coupled_globals") != ["globals/U", "gas_volume/pressure"]
            or any(type(constraints.get(k)) is not int or constraints[k] <= 0
                   for k in ("strong_velocity_slots", "fixed_coordinate_slots"))):
        raise Refusal("current AZ pin/layout/global-constraint compliance is incomplete")
    return evidence


@contextmanager
def safe_session(backend, d, output, budget):
    """Retain an operation's primary BaseException if session teardown also fails."""
    manager = backend.session(d, output, budget)
    problem = manager.__enter__()
    primary = None
    try:
        yield problem
    except BaseException as error:
        primary = error
    finally:
        try:
            manager.__exit__(type(primary) if primary is not None else None,
                             primary, primary.__traceback__ if primary is not None else None)
        except BaseException as error:
            if primary is None:
                primary = error
            elif error is not primary:
                primary.add_note("session teardown failed: " + repr(error))
    if primary is not None:
        raise primary


def lifecycle(backend, budget, inputs, config, output, *, action_id, provenance):
    """Fresh inputs, exact parent restoration, own solved case, warm and cold checks.

    backend supplies the AZ-compatible session/load/save/roundtrip/coverage and
    immutable-custody methods. No native Newton or continuation entry is used.
    Publication is outside this function: its result is an unaccepted candidate
    until complete teardown, custody and restoration have succeeded.
    """
    cfg = settings(config)
    backend.max_history_values_per_pass = cfg["max_history_values_per_pass"]
    q.shared.exact(inputs, {"previous", "reference"}, "two input declarations")
    for item in inputs.values():
        q.model.validate_case(item["case"])
        if any(item["case"]["tolerances"][k] != v for k, v in q.shared.GATES.items()):
            raise Refusal("the five raw gates may not be changed")
    progress = Progress()
    backend.progress = progress
    budget.debit("codec")
    frozen_inputs = copy.deepcopy(inputs)
    budget.debit("invariant")
    custody = backend.custody(inputs)
    observations = []
    for role in ("previous", "reference"):
        d = inputs[role]
        with safe_session(backend, d, Path(output) / (role + "-solver"), budget) as problem:
            backend.require_empty(problem)
            input_coverage = coverage_receipt(backend.load_input(problem, d))
            backend.require_empty(problem)
            baseline = backend.observe(problem)
            metadata = backend.input_metadata(problem, d)
            # The input must pass unchanged raw gates before its vector is used.
            def inspect():
                proof = qualify(backend, problem, d["case"], budget)
                compliance_receipt(backend, problem)
                return proof
            _, evidence = transaction(backend, problem, budget, inspect)
            if backend.observe(problem) != baseline or not evidence["full_current_process_restored"]:
                raise Refusal("qualified input was not restored")
            if role == "previous":
                observations.append({"observation": baseline, "metadata": metadata})
                continue
            compatible_inputs(observations[0]["metadata"], metadata)
            reference = baseline

            def produce():
                solved = correct(backend, problem, budget, observations[0]["observation"], reference,
                                 cfg, progress=progress)
                expected_live = copy.deepcopy(d["case"])
                expected_live["physics"]["ca_in"] = solved["p"]
                if problem.case != expected_live:
                    raise Refusal("solved own case differs from solved Ca")
                budget.debit("codec")
                child_case = child_case_for(inputs["previous"]["case"], d["case"], solved["p"],
                                            action_id, provenance)
                # Identity is Python case metadata; no PDE parameter or hook changes.
                problem.case = copy.deepcopy(child_case)
                warm = qualify(backend, problem, child_case, budget)
                compliance = compliance_receipt(backend, problem)
                budget.debit("codec")
                case_record = backend.save_case(child_case, Path(output) / "solved-case.json")
                state = Path(output) / "child.dump"
                backend.save(problem, state)
                budget.debit("codec")
                saved_record = backend.state_record(state)
                declaration = backend.child_declaration(d, child_case, case_record, warm["state"])
                coverage = coverage_receipt(backend.roundtrip_child(problem, declaration, state))
                repeated = qualify(backend, problem, child_case, budget)
                if repeated != warm:
                    raise Refusal("warm reload changed child state or raw gates")
                return {"solved": solved, "case": child_case, "case_record": case_record,
                        "state_record": saved_record, "state_path": str(state), "warm": warm,
                        "compliance": compliance, "coverage": coverage, "input_coverage": input_coverage,
                        "declaration": declaration}

            child, restore_evidence = transaction(backend, problem, budget, produce)
            if backend.observe(problem) != reference or not restore_evidence["full_current_process_restored"]:
                raise Refusal("exact reference restoration failed")
            child["reference_restore"] = restore_evidence
    with safe_session(backend, child["declaration"], Path(output) / "cold-solver", budget) as problem:
        backend.require_empty(problem)
        cold_coverage = coverage_receipt(backend.load_child(problem, child["declaration"], child["state_path"]))
        backend.require_empty(problem)
        baseline = backend.observe(problem)
        def inspect_cold():
            cold = qualify(backend, problem, child["case"], budget)
            compliance = compliance_receipt(backend, problem)
            if cold != child["warm"]:
                raise Refusal("fresh-Problem cold state or raw measurements differ")
            return cold, compliance
        (cold, cold_compliance), evidence = transaction(backend, problem, budget, inspect_cold)
        if backend.observe(problem) != baseline or not evidence["full_current_process_restored"]:
            raise Refusal("cold process restoration failed")
    budget.debit("invariant")
    if inputs != frozen_inputs or backend.custody(inputs) != custody:
        raise Refusal("immutable input metadata/custody changed")
    lineage = backend.lineage(inputs)
    arc = compact_arclength(child["solved"], budget)
    audit = budget.audit()
    progress.accepted_steps = 0
    progress.update_status = "QUALIFIED_PENDING_PROCESS_EXIT"
    return {"schema": SCHEMA + "/candidate", "kind": KIND,
            "native_qualified": False, "artifact_status": "unpublished_candidate",
            "case": child["case_record"], "solved_case": child["case"],
            "state": child["state_record"], "checks": {"warm": child["warm"], "cold": cold},
            "qualification_evidence": {"warm": {"coverage": child["coverage"], "compliance": child["compliance"]},
                                       "cold": {"coverage": cold_coverage, "compliance": cold_compliance}},
            "restoration": {"reference": child["reference_restore"], "cold": evidence},
            "arclength": arc,
            "progress": copy.deepcopy(vars(progress)), "nonclaims": dict(NONCLAIMS),
            "cache_contract": copy.deepcopy(CACHE_CONTRACT),
            "parents": copy.deepcopy(inputs), "lineage": lineage,
            "budget": audit}


class NativeBackend(az.NativeBackend):
    """Pinned AZ adapter with visible restoration and mandatory process teardown.

    Ordinary residual/J assembly may alter internal caches. No native linear
    solve or factor reuse is permitted, including after probe restoration. The
    returned CSR is factored afresh by the runner's SciPy bordered solve.
    """
    def preflight(self, resources):
        # Source/environment binding is checked by prepare before this boundary.
        # This metadata/resource check neither imports nor constructs pyoomph.
        if q.model.PYOOMPH_COMMIT != PIN:
            raise Refusal("unsupported native API pin")
        if any(not callable(getattr(az.NativeBackend, name, None)) for name in
               ("snapshot", "restore", "process_record", "load", "save", "roundtrip")):
            raise Refusal("complete AZ restoration/serialization route unavailable")
        return super().preflight(resources)

    def require_empty(self, problem):
        empty_continuation(problem, self.budget)
        self.budget.debit("invariant")
        if (float(problem._azimuthal_mode_param_m.value) != 0
                or problem._get_solved_residual() != ""):
            raise Refusal("ordinary m=0 residual is required")

    @contextmanager
    def stationary_assembly(self, problem):
        """Use the adopted stationary operator without rewriting physical history.

        Match paper_bubble._stationary_residual's reversible stepper override.
        Charge every forward/restore hook slot before changing any stepper, so
        cleanup cannot be denied by an exhausted work budget. Outer transactions
        independently compare all history, time and visible process fields.
        """
        steppers = [problem.time_stepper_pt(i) for i in range(problem.ntime_stepper())]
        steady = [stepper.is_steady() for stepper in steppers]
        if steppers:
            self.budget.debit("hook", 2 * len(steppers))
        primary = None
        try:
            for stepper in steppers:
                stepper.make_steady()
            yield
        except BaseException as error:
            primary = error
        finally:
            for stepper, was_steady in zip(steppers, steady, strict=True):
                try:
                    stepper.make_steady() if was_steady else stepper.undo_make_steady()
                    if stepper.is_steady() != was_steady:
                        raise Refusal("stationary assembly stepper restoration differs")
                except BaseException as error:
                    if primary is None:
                        primary = error
                    elif primary is not error:
                        primary.add_note("stationary stepper restoration failed: " + repr(error))
        if primary is not None:
            raise primary

    @contextmanager
    def session(self, d, output, budget):
        self.budget = budget
        self.runtime_fence = q.runtime_fences(budget.reservation["resources"])
        if self.runtime_fence != getattr(self, "preflight_fence", None):
            raise Refusal("native session differs from preflight resource fences")
        budget.debit("construct")
        from pyoomph.generic.mpi import get_mpi_nproc
        from pyoomph.meshes import mesh as meshes
        from pyoomph.meshes import meshstate
        from runners.extract_paper_port import _clear_completed_failure_frames, preserving_context
        nproc = get_mpi_nproc()
        if q.model.PYOOMPH_COMMIT != PIN or type(nproc) is not int or nproc not in (0, 1):
            raise Refusal("only pinned serial fresh reconstruction is supported")
        cls = q.model._native_problem_types()[0]
        for name in ("get_current_dofs", "set_current_dofs", "get_residuals", "assemble_jacobian",
                     "assembly_handler_pt", "actions_after_change_in_global_parameter",
                     "actions_after_newton_step", "get_arclength_dof_derivative_vector",
                     "get_arclength_dof_current_vector"):
            if not callable(getattr(cls, name, None)):
                raise Refusal("pinned native route unavailable: " + name)
        self.coverage, self.mode = q.Coverage(budget, meshstate), "construct"
        bulk = (meshes.MeshFromTemplate1d, meshes.MeshFromTemplate2d, meshes.MeshFromTemplate3d)
        load_origins = {name: getattr(cls, name) for name in (
            "load_state", "_load_state", "_define_state_file")}
        with q.native_guards(cls, bulk, meshes.ODEStorageMesh, meshstate, self), guarded(
                cls, self, load_origins=load_origins):
            problem = q.model.build_problem(d["case"], initial_bond=d["case"]["physics"]["bond"])
            self.problem = problem
            with preserving_context(problem):
                try:
                    problem.set_output_directory(str(output))
                    problem.set_linear_solver("superlu")
                    problem.set_c_compiler("system")
                    problem.initial_adaption_steps, problem.project_initial_conditions = 0, False
                    problem.setup_for_stability_analysis(azimuthal_stability=True, analytic_hessian=False)
                    problem.initialise()
                    if problem.is_distributed():
                        raise Refusal("distributed restoration is unsupported")
                    # Keep the reference-policy binding wrapper alive while its
                    # identity is compared; transient wrapper allocation is not
                    # a reliable record of the underlying visible handler.
                    self.handler_anchor = problem.assembly_handler_pt()
                    self.mode = "observe"
                    self.require_empty(problem)
                    yield problem
                except BaseException as error:
                    _clear_completed_failure_frames(error)
                    raise
                finally:
                    self.handler_anchor = None
                    self.problem = None

    def snapshot(self, problem):
        self.require_empty(problem)
        saved = super().snapshot(problem)
        try:
            self.require_empty(problem)
            saved["owned_before"] = self.observe(problem)
            return saved
        except BaseException:
            self.release_snapshot(saved)
            raise

    def restore(self, problem, saved):
        super().restore(problem, saved)
        self.require_empty(problem)
        if self.observe(problem) != saved["owned_before"]:
            raise Refusal("full owned iterate restoration differs")

    def observe(self, problem):
        self.budget.debit("dof_read")
        u, _ = problem.get_current_dofs()
        return {"u": vector(u).tolist(), "p": float(problem.get_global_parameter("Ca_in").value),
                "invariants": self.invariant_record(problem)}

    def invariant_record(self, problem):
        # Complete histories/steppers, layout, pins, activation, ownership and
        # residual mode are compared independently of current free unknowns/Ca.
        self.budget.debit("invariant")
        signature = self.signature(problem)
        process = self.process_record(problem)
        process.pop("case", None)
        process["parameters"].pop("Ca_in", None)
        declared_case = copy.deepcopy(problem.case)
        declared_case["physics"].pop("ca_in", None)
        return {"process": process, "layout": signature["layout"],
                "case_without_ca": declared_case,
                "pins": signature["actual_pins"], "time": signature["time"],
                "pinned": signature["arrays"]["pinned_values_with_positions"],
                "mask": signature["arrays"]["positional_dof_mask"],
                "solved_residual": problem._get_solved_residual(),
                "handler_identity": id(problem.assembly_handler_pt()),
                "histories": self.history_record(problem)}

    def history_record(self, problem):
        # Enumerate semantic storage, including pinned and elemental histories.
        # The extra history levels of individual Data objects need not equal the
        # Problem's primary BDF stepper's storage length.
        self.budget.debit("coverage_calls")
        ceiling = getattr(self, "max_history_values_per_pass", None)
        if type(ceiling) is not int or ceiling <= 0:
            raise Refusal("finite per-history-pass ceiling is unbound")
        entries, total = [], 0
        def metadata(role, data):
            nonlocal total
            nv, nt = data.nvalue(), data.ntstorage()
            if type(nv) is not int or nv < 0 or type(nt) is not int or nt < 1:
                raise Refusal("invalid semantic Data metadata")
            total += nv * max(0, nt - 1)
            if total > ceiling:
                raise Refusal("semantic history pass exceeds declared value ceiling")
            entries.append((role, data, nv, nt))
        for name, mesh in sorted(problem._meshdict.items()):
            if hasattr(mesh, "get_element"):
                element = mesh.get_element()
                for i in range(element.ninternal_data()):
                    metadata([name, "ode", i], element.internal_data_pt(i))
                continue
            for i, node in enumerate(mesh.nodes()):
                metadata([name, "node", i], node)
                metadata([name, "position", i], node.variable_position_pt())
            for i, element in enumerate(mesh.elements()):
                for j in range(element.ninternal_data()):
                    metadata([name, "element", i, j], element.internal_data_pt(j))
        for mesh in sorted(problem._interfacemeshes, key=lambda m: m.get_full_name()):
            for i, element in enumerate(mesh.elements()):
                for j in range(element.ninternal_data()):
                    metadata([mesh.get_full_name(), "interface", i, j], element.internal_data_pt(j))
        # One durable debit, including for an empty pass, before any value_at_t.
        # Duplicate semantic slots remain distinct and retain their old order.
        self.budget.debit("storage_values", total)
        return [[role, nv, nt, [[float(data.value_at_t(t, i)) for i in range(nv)]
                               for t in range(1, nt)]] for role, data, nv, nt in entries]

    def check_invariants(self, problem, before):
        self.require_empty(problem)
        if self.invariant_record(problem) != before["invariants"]:
            raise Refusal("history/pins/layout/activation/mode/ownership/Python eigen cache changed")

    def write_parameter(self, problem, p):
        problem.get_global_parameter("Ca_in").value = p
        problem.case = copy.deepcopy(problem.case)
        problem.case["physics"]["ca_in"] = p

    def write_dofs(self, problem, values):
        problem.set_current_dofs(values)

    def parameter_hook(self, problem):
        problem.actions_after_change_in_global_parameter("Ca_in")

    def update_hook(self, problem):
        problem.actions_after_newton_step()

    def residual(self, problem):
        with self.stationary_assembly(problem):
            return problem.get_residuals()

    def jacobian(self, problem):
        with self.stationary_assembly(problem):
            return problem.assemble_jacobian(with_residual=True, which_one="", global_csr=True)

    def load_input(self, problem, d):
        receipts = self.load(problem, d, d["owned"]["state"]["path"], d["owned"])
        az.anchor.compatible_signature(self.signature(problem), d["parent"]["baseline"])
        return receipts

    def input_metadata(self, problem, d):
        signature = self.signature(problem)
        q.validate_current_signature(signature, d)
        return {"case": copy.deepcopy(problem.case), "layout": signature["layout"],
                "actual_pins": signature["actual_pins"],
                "positional_dof_mask": signature["arrays"]["positional_dof_mask"],
                "topology": {key: d["candidate"]["companions"][key]["sha256"]
                             for key in ("msh", "geo_unrolled")},
                "model": {"source_base": BASE, "pyoomph": PIN, "template": q.TEMPLATE}}

    def save_case(self, case, path):
        payload = (json.dumps(case, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        self.budget.debit("storage_bytes", len(payload))
        q.shared.exclusive(path, case)
        return q.record(path)

    def state_record(self, path):
        return q.record(path)

    def child_declaration(self, d, case, record, signature):
        result = copy.deepcopy(d)
        result["case"] = copy.deepcopy(case)
        result["case_record"] = record
        result["candidate"]["case"] = record
        result["candidate"]["layout"] = signature["layout"]
        result["candidate"]["bc_marker"] = signature["bc_cache_marker"]
        q.validate_current_signature(signature, result)
        return result

    def roundtrip_child(self, problem, d, state):
        return self.roundtrip(problem, d, state, d["owned"])

    def load_child(self, problem, d, state):
        spelling = os.path.relpath(Path(d["owned"]["msh"]["path"]), Path(state).parent)
        companions = {**d["owned"], "exchange": {spelling: d["owned"]["msh"]["path"]}}
        return self.load(problem, d, state, companions)

    def custody(self, inputs):
        return {role: bounded_inventory(d["candidate"]["parent_root"], self.budget)
                for role, d in inputs.items()}

    def lineage(self, inputs):
        return {role: copy.deepcopy(d["parent"]["lineage"]) for role, d in inputs.items()}


def source_contract(policy, component, environment):
    """Only three additions to the fixed current-AZ producer; helpers stay exact."""
    q.runner.require_clean_source(component)
    q.runner.require_pinned_environment(environment)
    head = component["head"]
    if component != q.runner.component_revision(ROOT):
        raise Refusal("live source changed")
    raw = q.runner._git(ROOT, "diff", "--no-renames", "--no-ext-diff", "--no-textconv",
                        "--name-status", BASE, head)
    changes = [] if raw is None else [line.split("\t") for line in raw.decode().splitlines()]
    if (len(changes) != 3 or {tuple(v) for v in changes} != {("A", name) for name in PATHS}
            or q.runner._git(ROOT, "merge-base", "--is-ancestor", BASE, head) is None):
        raise Refusal("owned pseudoarc producer must add exactly its three paths")
    if any(not Path(module.__file__).resolve().is_relative_to(ROOT)
           for module in (az, q, q.model, q.shared, q.runner, q.final, az.anchor, az.ca)):
        raise Refusal("foreign producer helper import")
    for name in PATHS:
        if q.runner._git(ROOT, "show", head + ":" + name) != (ROOT / name).read_bytes():
            raise Refusal("uncommitted producer bytes")
    expected = {"source_commit": head, "driver_sha256": q.runner.sha256_file(ROOT / DRIVER),
                "pyoomph_commit": PIN, "native_core_sha256": environment["native_core"]["sha256"]}
    if q.model.PYOOMPH_COMMIT != PIN or any(policy.get(k) != v for k, v in expected.items()):
        raise Refusal("producer source/environment binding differs")


POLICY_KEYS = {"schema", "action_id", "parents", "arclength", "attempt", "output",
               "output_identity", "work_not_after_utc", "not_after_utc", *q.SOURCE_KEYS}


def parent_contract(record, source):
    """Consume original qualified AZ parents or this producer's own solved case.

    New children require a separate root record proving actual process exit and
    publication. Merely possessing an unpublished candidate is insufficient.
    """
    parent = q.read_bound(record)
    if parent.get("schema") == az.SCHEMA + "/parent":
        return az.parent_contract(record, BASE)
    q.shared.exact(parent, {"schema", "kind", "case", "evidence"}, "owned parent")
    if parent["schema"] != SCHEMA + "/parent" or parent["kind"] != KIND:
        raise Refusal("unsupported current AZ parent producer")
    evidence = q.shared.exact(q.read_bound(parent["evidence"]),
        {"schema", "root_qualification", "result", "policy", "native_wait", "cli"}, "owned parent evidence")
    if evidence["schema"] != SCHEMA + "/child-parent":
        raise Refusal("owned pseudoarc parent evidence schema differs")
    root, result, policy, wait, cli = (q.read_bound(evidence[key]) for key in
                                     ("root_qualification", "result", "policy", "native_wait", "cli"))
    # Exit evidence is external to the producer. A saved/published candidate or
    # a successful Python return alone cannot establish process teardown.
    if (any(value.get("cache_contract") != CACHE_CONTRACT for value in (root, result))
            or root.get("successful_process_teardown") is not True
            or result.get("nonclaims") != NONCLAIMS):
        raise Refusal("owned parent cache limitation or successful process teardown absent")
    case = q.model.validate_case(q.read_bound(parent["case"]))
    q.shared.exact(cli, {"schema", "stdout", "ack"}, "owned producer CLI")
    q.artifact(cli["stdout"])
    ack = cli["ack"]
    if (root.get("status") != "CURRENT_AZ_OWNED_PSEUDOARC_WARM_COLD_QUALIFIED"
            or root.get("source_commit") != source or policy.get("source_commit") != source
            or root.get("result_record") != evidence["result"]
            or result.get("schema") != SCHEMA + "/result" or result.get("kind") != KIND
            or result.get("current_source", {}).get("head") != source
            or result.get("current_source", {}).get("clean") is not True
            or result.get("policy") != evidence["policy"]
            or result.get("case") != parent["case"] or result.get("solved_case") != case
            or root.get("case") != parent["case"]
            or root.get("qualified_current_state") != result.get("state")
            or root.get("qualified_companions") != result.get("companions")
            or result.get("producer_checks_passed") is not True
            or result.get("native_qualified") is not False
            or result.get("artifact_status") != "candidate_pending_successful_return_and_process_exit"
            or result.get("ordinary_parent_eligible") is not False
            or root.get("native_wait") != evidence["native_wait"]
            or type(root.get("native_pid")) is not int or root["native_pid"] <= 0
            or wait.get("pid") != root["native_pid"] or wait.get("waited_pid") != root["native_pid"]
            or any(type(wait.get(key)) is not int or wait[key] != 0 for key in ("exitcode", "wait_status"))
            or type(root.get("native_exitcode")) is not int or root["native_exitcode"] != 0
            or cli.get("schema") != SCHEMA + "/producer-cli"
            or ack.get("schema") != SCHEMA + "/ack"
            or ack != root.get("publication_ack")
            or ack.get("policy") != evidence["policy"] or ack.get("result") != evidence["result"]
            or ack.get("state") != result.get("state") or ack.get("case") != parent["case"]
            or ack.get("kind") != KIND or ack.get("acceptance_requires_process_exit_zero") is not True
            or ack.get("cache_contract") != CACHE_CONTRACT):
        raise Refusal("owned parent case, source, exit or publication binding differs")
    for key in ("all5pass_warm_and_cold", "warm_cold_state_and_measurements_equal",
                "complete_encoded_coverage_and_current_constraints", "arclength_constraint_passed",
                "no_contrary_failure_or_pending_artifacts", "full_current_process_restored"):
        if root.get(key) is not True:
            raise Refusal("owned parent qualification predicate absent: " + key)
    cfg = settings(policy["arclength"])
    parent_cases = {role: q.model.validate_case(q.read_bound(
        q.read_bound(policy["parents"][role])["case"])) for role in ("previous", "reference")}
    if parent_cases["previous"]["case_id"] == parent_cases["reference"]["case_id"]:
        raise Refusal("owned parent inputs repeat a case identity")
    expected_case = child_case_for(parent_cases["previous"], parent_cases["reference"],
                                   case["physics"]["ca_in"], policy["action_id"], policy["parents"])
    if case != expected_case:
        raise Refusal("owned parent solved child identity or PDE controls differ")
    if (result.get("progress", {}).get("accepted_steps") != 0
            or result.get("progress", {}).get("update_status") != "QUALIFIED_PENDING_PROCESS_EXIT"):
        raise Refusal("producer must leave acceptance pending external process exit")
    if (result.get("arclength", {}).get("p") != case["physics"]["ca_in"]
            or abs(finite(result["arclength"]["constraint"], "saved arclength error")) > cfg["arclength_tolerance"]):
        raise Refusal("owned parent solved Ca/arclength constraint differs")
    publication = q.shared.exact(ack.get("publication_receipt"),
        {"temporary", "temporary_complete", "publication_attempted", "published",
         "directory_fsync_completed", "identity_verified_after"}, "owned publication")
    if (publication["temporary"] != ".owned-pseudoarc-child.json.pending"
            or any(publication[k] is not True for k in publication if k != "temporary")):
        raise Refusal("owned parent atomic publication incomplete")
    checks = result.get("checks", {})
    if set(checks) != {"warm", "cold"} or checks["warm"] != checks["cold"]:
        raise Refusal("owned parent exact warm/cold observations differ")
    candidate = q.shared.exact(result.get("candidate"), q.CANDIDATE_KEYS, "owned candidate")
    for role in ("warm", "cold"):
        item = checks[role]
        if item.get("checks") != q.raw_checks(item["measurements"], case):
            raise Refusal("owned parent raw qualification differs")
        q.validate_current_signature(item["state"], {"candidate": candidate, "case": case})
    if (candidate["case"] != parent["case"] or candidate["state"] != result["state"]
            or candidate["companions"] != result["companions"]):
        raise Refusal("owned parent restart state or solved own case differs")
    for item in (candidate["state"], candidate["companions"]["msh"], candidate["companions"]["geo_unrolled"]):
        q.artifact(item)
    if (root.get("pyoomph_commit") != PIN or policy.get("pyoomph_commit") != PIN
            or root.get("native_core_sha256") != policy.get("native_core_sha256")
            or policy.get("driver_sha256") != q.runner.sha256_file(ROOT / DRIVER)):
        raise Refusal("owned parent native/producer bytes differ")
    directory = q.shared.canonical(str(Path(evidence["result"]["path"]).parent), directory=True)
    if any(p.name.endswith(".pending") or "failure" in p.name for p in directory.iterdir()):
        raise Refusal("owned parent has pending or contrary failure evidence")
    spent = Path(policy["attempt"]["path"]).parent / ("owned-pseudoarc-" + policy["action_id"] + ".spent.failure.json")
    pending_spent = spent.with_name("." + spent.name + ".pending")
    if any(p.exists() or p.is_symlink() for p in (spent, pending_spent)):
        raise Refusal("owned parent's spent-side failure contradicts acceptance")
    lineage = result.get("lineage")
    if (not isinstance(lineage, dict) or set(lineage) != {"previous", "reference", "policy"}
            or lineage["policy"] != evidence["policy"]
            or any(not isinstance(lineage[k], list) or not 1 <= len(lineage[k]) <= az.MAX_LINEAGE
                   for k in ("previous", "reference"))):
        raise Refusal("owned parent lineage is incomplete")
    for role in ("previous", "reference"):
        if (any(not isinstance(v, dict) or set(v) != {"path", "sha256"} or not q.sha(v["sha256"])
                for v in lineage[role])
                or len({v["sha256"] for v in lineage[role]}) != len(lineage[role])):
            raise Refusal("owned parent lineage contains an invalid or repeated ancestor")
    # Both paths remain explicit; the next reference ancestry follows this
    # producer's reference while the second secant input remains separately bound.
    return {"records": evidence, "root": root, "result": result, "policy": policy,
            "state": result["state"], "companions": result["companions"],
            "baseline": checks["warm"]["state"], "candidate": candidate,
            "lineage": [*lineage["reference"], evidence["policy"]],
            "case": case, "case_record": parent["case"], "parent_record": record, "kind": KIND}


def prepare(policy_record, *, component=None, environment=None):
    policy = q.shared.exact(q.read_bound(policy_record), POLICY_KEYS, "owned pseudoarc policy")
    if policy["schema"] != SCHEMA:
        raise Refusal("separate owned pseudoarc policy required")
    q.shared.identifier(policy["action_id"])
    settings(policy["arclength"])
    for key in ("work_not_after_utc", "not_after_utc"):
        q.shared.check_time(policy[key])
    if datetime.fromisoformat(policy["work_not_after_utc"]) > datetime.fromisoformat(policy["not_after_utc"]):
        raise Refusal("work deadline exceeds rollback/publication deadline")
    component = q.runner.component_revision(ROOT) if component is None else component
    environment = q.runner.pyoomph_revision() if environment is None else environment
    source_contract(policy, component, environment)
    q.shared.exact(policy["parents"], {"previous", "reference"}, "two AZ input parents")
    inputs = {}
    for role, record in policy["parents"].items():
        parent = parent_contract(record, component["head"])
        case = parent["case"]
        if (case["physics"]["problem"] != "finite_gas_bubble"
                or case["mesh"]["template"] != q.TEMPLATE["class"]
                or any(case["tolerances"][k] != v for k, v in q.shared.GATES.items())
                or parent["root"]["native_core_sha256"] != policy["native_core_sha256"]
                or parent["root"]["pyoomph_commit"] != PIN):
            raise Refusal("input model, fixed gates or native build differs")
        if policy_record["sha256"] in {v["sha256"] for v in parent["lineage"]}:
            raise Refusal("cyclic producer lineage")
        if len(parent["lineage"]) >= az.MAX_LINEAGE:
            raise Refusal("owned producer lineage bound exhausted")
        inputs[role] = {"case": case, "candidate": parent["candidate"], "parent": parent,
                        "case_record": parent["case_record"], "parent_record": record}
    # Runtime metadata additionally verifies actual DOF order, pins and topology.
    a, b = (inputs[k]["case"] for k in ("previous", "reference"))
    expected = copy.deepcopy(a); expected["case_id"] = b["case_id"]
    expected["physics"]["ca_in"] = b["physics"]["ca_in"]
    if (expected != b or a["physics"]["ca_in"] == b["physics"]["ca_in"]
            or a["case_id"] == b["case_id"]):
        raise Refusal("two input cases must differ only in Ca and identity")
    attempt = q.read_bound(policy["attempt"])
    if attempt != {"schema": SCHEMA + "/attempt", "action_id": policy["action_id"],
            "parents": policy["parents"], "arclength": policy["arclength"], "output": policy["output"],
            "runner": str(ROOT / DRIVER), **{k: policy[k] for k in q.SOURCE_KEYS}}:
        raise Refusal("owned attempt binding differs")
    az.producer_custody(policy_record, policy)
    output = q.output_path(policy["output"])
    for d in inputs.values():
        protect_custody(output, d["parent"])
    identity = q.shared.exact(policy["output_identity"], {"mode", "parent", "directory"}, "output identity")
    if (output.parent != Path(policy["attempt"]["path"]).parent
            or q.shared.directory_identity(output.parent) != identity["parent"]):
        raise Refusal("attempt/output parent identity differs")
    if identity["mode"] == "absent":
        if output.exists() or output.is_symlink() or identity["directory"] is not None:
            raise Refusal("owned output is occupied")
    elif (identity["mode"] != "precreated_empty" or not output.is_dir() or any(output.iterdir())
          or q.shared.directory_identity(output, timestamps=True) != identity["directory"]):
        raise Refusal("precreated output changed")
    return {"policy_record": policy_record, "policy": policy, "inputs": inputs,
            "component": component, "environment": environment, "metadata_checked": True,
            "native_admission": False, "native_qualified": False}


def protect_custody(output, parent):
    if parent["kind"] != KIND:
        return az.anchor.protect_custody(output, parent)
    roots = [ROOT, q.shared.canonical(parent["candidate"]["parent_root"], directory=True)]
    records = [parent["case_record"], parent["state"], parent["companions"]["msh"],
               parent["companions"]["geo_unrolled"], parent["policy"]["attempt"]]
    records.extend(v for v in parent["records"].values() if isinstance(v, dict) and "path" in v)
    roots.extend(q.shared.canonical(v["path"]).parent for v in records)
    for writable in (output, output.parent):
        if any(writable.is_relative_to(p) or p.is_relative_to(writable) for p in roots):
            raise Refusal("owned output/attempt overlaps immutable producer custody")


def admission_for(record, d):
    admission = q.shared.exact(q.read_bound(record),
        {"schema", "policy", "reservation", "not_after_utc"}, "owned admission")
    reservation = q.shared.exact(q.read_bound(admission["reservation"]),
        {"schema", "policy", "caps", "cleanup_reserve", "decoder_limits", "resources",
         "whole_allowance_reserved", "prior_expenditure", "historical_totals", "not_after_utc",
         "failure_storage_bytes"}, "owned reservation")
    for value, suffix in ((admission, "/admission"), (reservation, "/reservation")):
        if value["schema"] != SCHEMA + suffix or value["policy"] != d["policy_record"]:
            raise Refusal("owned subordinate authority does not bind this step")
        q.shared.check_time(value["not_after_utc"])
        if datetime.fromisoformat(value["not_after_utc"]) > datetime.fromisoformat(d["policy"]["not_after_utc"]):
            raise Refusal("subordinate authority extends the policy")
    if reservation["whole_allowance_reserved"] is not True:
        raise Refusal("complete allowance must be permanently reserved")
    # Reuse the tested finite-vector validator; no ledger or calls occur here.
    Budget(reservation["caps"], reservation["cleanup_reserve"], sink=lambda _: None, boundary=lambda _: None)
    caps, reserve = reservation["caps"], reservation["cleanup_reserve"]
    # The cold-inspect frame enters after 7+K loads and holds its full reserve r.
    # Probe k enters after 3+k loads while produce already holds another r.
    # Each load needs both hooks, whose declared reserves can differ.
    corrections = d["policy"]["arclength"]["max_corrections"]
    for key in ("load_reset", "load_stationary_hook"):
        load_bound = 7 + corrections + reserve[key]
        if corrections >= 1:
            load_bound = max(load_bound, 3 + corrections + 2 * reserve[key])
        if caps[key] < load_bound:
            raise Refusal("complete bounded load hook allowance is unbound")
    if (caps["predictor_entry"] != 1 or caps["corrector_entry"] != 1
            or caps["correction_attempt"] != d["policy"]["arclength"]["max_corrections"]
            or any(reserve[k] < v for k, v in cleanup_minima(d["policy"]["arclength"]).items())
            or type(reservation["failure_storage_bytes"]) is not int or reservation["failure_storage_bytes"] <= 0):
        raise Refusal("one predictor/corrector, exact K or protected cleanup is unbound")
    for key in ("predictor_entry", "corrector_entry", "correction_attempt", "sparse_border",
                "sparse_factor", "sparse_solve", "update_attempt", "parameter_probe"):
        if reserve[key]:
            raise Refusal("rollback may not run a predictor, correction or sparse solve")
    limits = q.shared.exact(reservation["decoder_limits"],
        {"max_encoded_bytes", "max_decoded_bytes", "max_header_bytes"}, "finite decoder limits")
    if (any(type(v) is not int or v <= 0 for v in limits.values())
            or limits["max_header_bytes"] > limits["max_decoded_bytes"]):
        raise Refusal("decoder allocation bounds differ")
    resources = q.shared.exact(reservation["resources"],
        {"reservation_id", "host", "cpus", "memory_bytes"}, "native resources")
    q.shared.identifier(resources["reservation_id"])
    if (not isinstance(resources["host"], str) or not resources["host"]
            or not isinstance(resources["cpus"], list) or not resources["cpus"]
            or any(type(v) is not int or v < 0 for v in resources["cpus"])
            or len(resources["cpus"]) != len(set(resources["cpus"]))
            or type(resources["memory_bytes"]) is not int or resources["memory_bytes"] <= 0
            or any(not isinstance(reservation[k], dict) for k in ("prior_expenditure", "historical_totals"))):
        raise Refusal("runtime fences or historical accounting unbound")
    return admission, reservation


def bounded_inventory(root, budget):
    root = q.shared.canonical(root, directory=True)
    result, pending = {}, [root]
    while pending:
        directory = pending.pop()
        budget.debit("custody_entries")
        with os.scandir(directory) as stream:
            for entry in stream:
                budget.debit("custody_entries")
                if entry.is_symlink():
                    raise Refusal("input custody contains a symlink")
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                elif entry.is_file(follow_symlinks=False):
                    budget.debit("input_bytes", entry.stat(follow_symlinks=False).st_size)
                    result[str(path.relative_to(root))] = q.record(path)
                else:
                    raise Refusal("input custody contains unsupported storage")
    return result


class DurableBudget(Budget):
    """AZ-style permanent whole-attempt claim and fsynced pre-call JSONL ledger."""
    def __init__(self, d, admission_record, admission, reservation):
        self.d, self.admission_record = d, admission_record
        self.admission, self.reservation = admission, reservation
        self.decoder_limits = reservation["decoder_limits"]
        self.claim, self.claim_created, self.control_bytes = None, False, 0
        super().__init__(reservation["caps"], reservation["cleanup_reserve"],
                         sink=self.append, boundary=self.check_authority)

    def control_storage(self, count):
        if count > self.reservation["failure_storage_bytes"] - self.control_bytes:
            raise Refusal("ledger/claim/failure allowance exhausted before storage")
        self.control_bytes += count

    def check_authority(self, cleaning):
        admission, reservation = admission_for(self.admission_record, self.d)
        if admission != self.admission or reservation != self.reservation:
            raise Refusal("owned step authority changed")
        if not cleaning:
            q.shared.check_time(self.d["policy"]["work_not_after_utc"])
        q.shared.check_time(self.d["policy"]["not_after_utc"])

    def claim_once(self):
        self.check_authority(False)
        self.path = Path(self.d["policy"]["attempt"]["path"]).parent / (
            "owned-pseudoarc-" + self.d["policy"]["action_id"] + ".spent.json")
        payload = {"schema": SCHEMA + "/spent", "policy": self.d["policy_record"],
                   "admission": self.admission_record, "caps": self.caps,
                   "whole_allowance_spent": True, "refunds": False}
        self.control_storage(len((json.dumps(payload, sort_keys=True, indent=2) + "\n").encode()))
        q.shared.exclusive(self.path, payload)
        self.claim_created = True
        self.claim = q.record(self.path)
        self.ledger = self.path.with_suffix(".jsonl")
        fd = os.open(self.ledger, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        os.close(fd)

    def append(self, event):
        if self.claim is None:
            raise Refusal("operation before permanent whole-attempt claim")
        line = json.dumps(event, sort_keys=True, allow_nan=False) + "\n"
        self.control_storage(len(line.encode()))
        fd = os.open(self.ledger, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        with os.fdopen(fd, "a") as stream:
            if stream.write(line) != len(line):
                raise OSError("short pre-call ledger write")
            stream.flush()
            os.fsync(stream.fileno())

    def audit(self):
        result = super().audit()
        if self.claim != q.record(self.path):
            raise Refusal("spent claim changed")
        rows = [json.loads(row) for row in self.ledger.read_text().splitlines()]
        totals = dict.fromkeys(CAPS, 0)
        for row in rows:
            totals[row["operation"]] += row["units"]
        if rows != self.events or totals != self.used:
            raise Refusal("complete durable debit ledger differs")
        return {**result, "spent_claim": self.claim, "ledger": q.record(self.ledger),
                "control_storage_bytes": self.control_bytes}


def publication_cost(budget, value):
    budget.debit("codec")
    size = len((json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
    budget.debit("storage_bytes", size)
    return size


def check_command(command, d, admission_record):
    expected = [sys.executable, str(ROOT / DRIVER), "--policy", d["policy_record"]["path"],
                "--policy-sha256", d["policy_record"]["sha256"], "--admission", admission_record["path"],
                "--admission-sha256", admission_record["sha256"]]
    if command != expected:
        raise Refusal("execution requires the exact consumed command and control order")


def execute(declaration, admission_record, *, command, backend=None):
    """Admit, spend once, stage immutable inputs and publish only after restoration.

    Native execution requires separate finite admission and resource fences.
    Neither native nor injected backends create ROOT-qualified evidence here.
    """
    d = prepare(declaration["policy_record"])
    if d != declaration:
        raise Refusal("prepared producer declaration changed")
    check_command(command, d, admission_record)
    admission, reservation = admission_for(admission_record, d)
    backend = NativeBackend() if backend is None else backend
    backend.preflight(reservation["resources"])
    q.require_atomic_publication()
    output = q.output_path(d["policy"]["output"])
    budget = DurableBudget(d, admission_record, admission, reservation)
    backend.budget = budget
    custody = q.DirectoryCustody.open(output.parent, d["policy"]["output_identity"]["parent"])
    claimed, candidate = None, None
    deadline = min((d["policy"]["not_after_utc"], admission["not_after_utc"],
                    reservation["not_after_utc"]), key=datetime.fromisoformat)
    try:
        budget.claim_once()
        budget.debit("output_bytes", reservation["caps"]["output_bytes"])
        manifest = {"schema": SCHEMA + "/manifest", "policy": d["policy_record"],
                    "parents": d["policy"]["parents"], "source": d["component"],
                    "environment": d["environment"]}
        publication_cost(budget, manifest)
        claimed = q.claim_output(output, d["policy"]["output_identity"], manifest, custody)
        original_inventory = backend.custody(d["inputs"])
        inputs = copy.deepcopy(d["inputs"])
        for role, item in inputs.items():
            cli = q.read_bound(item["parent"]["records"]["cli"])
            budget.debit("input_bytes", q.shared.bound(cli["stdout"]).stat().st_size)
            rows = q.shared.bound(cli["stdout"]).read_text().splitlines()
            if not rows or json.loads(rows[-1]) != cli["ack"]:
                raise Refusal("qualified parent's actual CLI stdout differs from acknowledgement")
            state = q.shared.bound(item["candidate"]["state"])
            budget.debit("codec")
            budget.debit("input_bytes", state.stat().st_size)
            if (q.runner.state_mesh_references(state) != [item["candidate"]["companions"]["stored_path"]]
                    or q.runner.state_bc_cache_marker(state) != item["candidate"]["bc_marker"]):
                raise Refusal("input stream literal mesh/cache marker differs")
            budget.debit("codec")
            item["owned"] = az.bounded_copy(item, budget, output / ("owned-" + role))
        candidate = lifecycle(backend, budget, inputs, d["policy"]["arclength"], output,
                              action_id=d["policy"]["action_id"], provenance=d["policy"]["parents"])
        if backend.custody(d["inputs"]) != original_inventory:
            raise Refusal("parent custody changed during owned step")
        source_contract(d["policy"], q.runner.component_revision(ROOT), q.runner.pyoomph_revision())
        for role, record in d["policy"]["parents"].items():
            if parent_contract(record, d["component"]["head"]) != d["inputs"][role]["parent"]:
                raise Refusal("parent qualification changed")
        child_state = q.shared.bound(candidate["state"])
        owned = inputs["reference"]["owned"]
        spelling = "owned-reference/template.msh"
        budget.debit("codec")
        budget.debit("input_bytes", child_state.stat().st_size)
        if q.runner.state_mesh_references(child_state) != [spelling]:
            raise Refusal("saved child literal companion spelling differs")
        companions = {**owned, "stored_path": spelling,
                      "exchange": {spelling: owned["msh"]["path"]}}
        packet = {"schema": SCHEMA + "/restart", "policy": d["policy_record"],
                  "case": candidate["case"], "state": candidate["state"], "companions": companions}
        publication_cost(budget, packet)
        claimed.exclusive("restart.json", packet, not_after_utc=deadline)
        signature = candidate["checks"]["warm"]["state"]
        restart = {"case": candidate["case"], "packet": q.record(output / "restart.json"),
                   "manifest": q.record(output / "run-manifest.json"), "state": candidate["state"],
                   "companions": companions, "layout": signature["layout"],
                   "bc_marker": signature["bc_cache_marker"], "parent_root": str(output),
                   "template": copy.deepcopy(q.TEMPLATE)}
        result = {**candidate, "schema": SCHEMA + "/result", "policy": d["policy_record"],
                  "admission": admission_record, "current_source": d["component"],
                  "current_environment": d["environment"], "candidate": restart, "companions": companions,
                  "parents": d["policy"]["parents"], "producer_checks_passed": True,
                  "ordinary_parent_eligible": False,
                  "lineage": {**candidate["lineage"], "policy": d["policy_record"]},
                  "prior_expenditure": reservation["prior_expenditure"],
                  "historical_totals": reservation["historical_totals"],
                  "process_scope": q.PROCESS_SCOPE,
                  "artifact_status": "candidate_pending_successful_return_and_process_exit",
                  "output_accounting": "Whole output allowance reserved before writes; tree size is a "
                      "post-write check, not a filesystem quota. Central resource admission remains required."}
        total = 0
        for path in output.rglob("*"):
            budget.debit("custody_entries")
            if path.is_symlink():
                raise Refusal("output contains an unexpected symlink")
            if path.is_file(): total += path.stat().st_size
        remaining = reservation["caps"]["output_bytes"] - total
        if remaining <= 0:
            raise Refusal("final output tree exceeds whole reserved allowance")
        # Reserve the whole remaining result allowance before either encoding.
        # No debit may follow the final audit, whose digest binds the final ledger.
        budget.debit("codec", 3)  # ledger JSON decoding, size encoding, publication encoding
        budget.debit("input_bytes", reservation["failure_storage_bytes"])
        budget.debit("storage_bytes", remaining)
        result["budget"] = budget.audit()
        size = len((json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        if size > remaining:
            raise Refusal("encoded final result exceeds reserved remaining output")
        budget.boundary()
        claimed.exclusive("owned-pseudoarc-child.json", result, not_after_utc=deadline,
                          state_record=candidate["state"], bound_records=(owned["msh"], owned["geo_unrolled"]))
        budget.boundary()
        result["publication_receipt"] = copy.deepcopy(claimed.publications["owned-pseudoarc-child.json"])
        return result
    except BaseException as failure:
        if hasattr(backend, "progress"):
            backend.progress.accepted_steps = 0
            backend.progress.update_status = "FAILED_UNACCEPTED"
        if budget.claim_created:
            payload = q.diagnostic_value({"schema": SCHEMA + "/failure", "native_qualified": False,
                "cache_contract": copy.deepcopy(CACHE_CONTRACT),
                "error": repr(failure), "notes": getattr(failure, "__notes__", []),
                "used": budget.used, "spent_claim": budget.claim, "refunds": False,
                "progress": vars(backend.progress) if hasattr(backend, "progress") else None,
                "candidate_disposition": "UNACCEPTED_EVEN_IF_SAVED_OR_PUBLISHED"})
            try:
                budget.control_storage(len((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()))
                custody.exclusive(budget.path.stem + ".failure.json", payload, named=False)
            except BaseException as secondary:
                failure.add_note("spent-side failure receipt unavailable: " + repr(secondary))
        raise
    finally:
        primary = sys.exc_info()[1]
        teardown_error = None
        for owned_custody in (claimed, custody):
            if owned_custody is None: continue
            try:
                owned_custody.close()
            except BaseException as secondary:
                if primary is None:
                    if teardown_error is None:
                        teardown_error = secondary
                    else:
                        teardown_error.add_note("additional custody close failed: " + repr(secondary))
                else:
                    primary.add_note("custody close failed: " + repr(secondary))
        if teardown_error is not None:
            if hasattr(backend, "progress"):
                backend.progress.accepted_steps = 0
                backend.progress.update_status = "FAILED_UNACCEPTED"
            raise teardown_error


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--policy-sha256", required=True)
    parser.add_argument("--admission", type=Path)
    parser.add_argument("--admission-sha256")
    parser.add_argument("--check", action="store_true")
    try:
        # argparse otherwise silently accepts repeated single-valued options.
        for flag in ("--policy", "--policy-sha256", "--admission", "--admission-sha256", "--check"):
            if arguments.count(flag) > 1:
                raise Refusal("duplicate CLI control")
        try:
            options = parser.parse_args(arguments)
        except SystemExit as error:
            raise Refusal("producer command parse failed") from error
        record = {"path": str(options.policy), "sha256": options.policy_sha256}
        declaration = prepare(record)
        if options.check:
            if options.admission is not None or options.admission_sha256 is not None:
                raise Refusal("metadata checking grants no admission")
            print(json.dumps({"schema": SCHEMA + "/metadata", "metadata_checked": True,
                              "binary_integrity_verified": False, "native_admission": False,
                              "native_qualified": False, "native_execution_supported": True,
                              "cache_contract": copy.deepcopy(CACHE_CONTRACT)}))
            return 0
        if options.admission is None or options.admission_sha256 is None:
            raise Refusal("separate owned admission and digest are required")
        admission = {"path": str(options.admission), "sha256": options.admission_sha256}
        result = execute(declaration, admission, command=[sys.executable, str(ROOT / DRIVER), *arguments])
        print(json.dumps({"schema": SCHEMA + "/ack", "kind": KIND, "policy": record,
            "state": result["state"], "case": result["case"],
            "result": q.record(Path(declaration["policy"]["output"]) / "owned-pseudoarc-child.json"),
            "publication_receipt": result["publication_receipt"], "native_qualified": False,
            "acceptance_requires_process_exit_zero": True,
            "cache_contract": copy.deepcopy(CACHE_CONTRACT)}))
        return 0
    except (ValueError, OSError, TypeError, KeyError, RuntimeError, AttributeError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
