"""One current-basis m=0 search from a qualified negative-Ca AZ child.

The result describes the returned search region. It certifies neither a complete
finite spectrum nor leading-mode, historical-operator or physical-mode identity.
Metadata checking opens JSON/source only and grants no numerical execution.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import sys
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runners import paper_stationary_reconstruction as q
from runners import paper_current_az_ca_step as az

SCHEMA = "herrada-current-az-m0-search-v1"
DRIVER = "runners/paper_current_az_m0_spectrum.py"
PRODUCER = "4a36d8c67b09a937020beb90ae726b1ad3e6e197"
PATHS = {DRIVER, "tests/test_paper_current_az_m0_spectrum.py",
         "tests/test_paper_current_az_m0_spectrum_execution.py"}
Refusal = q.Refusal
CAPS = q.CAPS | {"eigensolve", "eigen_prepare", "matrix_assembly", "factorization",
                 "matrix_values", "eigenvector_values", "output_bytes"}
SEARCH = {"mode": 0, "shift": 0.001, "count": 8}
LIFECYCLE_MINIMA = {"construct": 1, "initialise": 1, "load_state": 2, "restore": 1,
    "measure_calls": 2, "get_residuals": 2, "signature_calls": 10, "snapshot": 11,
    "save_state": 11, "eigen_prepare": 4}
CACHES = ("_last_eigenvalues", "_last_eigenvectors", "_last_eigenvalues_m", "_last_eigenvalues_k")
POLICY_KEYS = {"schema", "action_id", "parent", "case", "attempt", "output", "output_identity",
               "not_after_utc", "search", "backward_error_max", *q.SOURCE_KEYS}
NONCLAIMS = {"finite_spectrum_complete": False, "global_dominance_qualified": False,
             "old_current_operator_equivalent": False, "mode_shapes_qualified": False,
             "paper_comparison_qualified": False,
             "ordinary_parent_eligible": False, "native_assembly_cache_identity_restored": False}


def exact(value, keys, role):
    return q.shared.exact(value, keys, role)


def read(value):
    return q.read_bound(value)


def source_contract(policy, component, environment):
    q.runner.require_clean_source(component)
    q.runner.require_pinned_environment(environment)
    if any(not Path(module.__file__).resolve().is_relative_to(ROOT) for module in
           (q, q.model, q.shared, q.corner, q.final, q.runner, az)):
        raise Refusal("consumer imported a helper from a foreign checkout")
    head = component["head"]
    if component != q.runner.component_revision(ROOT):
        raise Refusal("live consumer source changed")
    difference = q.runner._git(ROOT, "diff", "--no-renames", "--no-ext-diff", "--no-textconv",
                               "--name-status", PRODUCER, head)
    if q.runner._git(ROOT, "merge-base", "--is-ancestor", PRODUCER, head) is None or difference is None:
        raise Refusal("consumer ancestry/difference is unestablished")
    changes = [line.split("\t") for line in difference.decode().splitlines()]
    if (not changes or any(len(row) != 2 or row[0] != "A" or row[1] not in PATHS for row in changes)
            or len({row[1] for row in changes}) != len(changes) or DRIVER not in {row[1] for row in changes}):
        raise Refusal("consumer must be an additive three-path descendant of its producer")
    for name in (q.DRIVER, az.DRIVER, "runners/paper_current_m0_spectrum.py", DRIVER):
        committed = q.runner._git(ROOT, "show", head + ":" + name)
        if committed != (ROOT / name).read_bytes():
            raise Refusal("consumer/helper source is not the exact committed file")
    for name in (q.DRIVER, az.DRIVER, "runners/paper_current_m0_spectrum.py"):
        if q.runner._git(ROOT, "show", PRODUCER + ":" + name) != (ROOT / name).read_bytes():
            raise Refusal("qualified producer helper changed")
    expected = {"source_commit": head, "driver_sha256": q.runner.sha256_file(ROOT / DRIVER),
                "pyoomph_commit": q.model.PYOOMPH_COMMIT,
                "native_core_sha256": environment["native_core"]["sha256"]}
    if any(policy[key] != value for key, value in expected.items()):
        raise Refusal("consumer source/environment identity differs")



def parent_contract(record, case_record, case):
    """Consume the qualified Ca-child as itself, without reconstruction relabelling."""
    typed = exact(read(record), {"schema", "kind", "case", "evidence"}, "typed AZ m0 parent")
    if typed["schema"] != az.SCHEMA + "/parent" or typed["kind"] != "az_ca_child":
        raise Refusal("m0 AZ consumer requires a typed qualified AZ Ca-child")
    if typed["case"] != case_record:
        raise Refusal("AZ parent and m0 search case identity differ")
    ca = case["physics"]["ca_in"]
    if type(ca) not in (int, float) or not ca < 0:
        raise Refusal("AZ m0 consumer supports negative imposed Ca only")
    # PRODUCER is the truthful immutable producer pin. The separate source
    # contract proves this consumer is additive and all producer helpers match.
    value = az.parent_contract(record, PRODUCER)
    if (value["kind"] != "az_ca_child" or value["case_record"] != case_record
            or value["case"] != case
            or value["root"].get("ordinary_parent_eligible") is not False
            or value["result"].get("ordinary_parent_eligible") is not False):
        raise Refusal("qualified AZ parent identity or special-parent scope differs")
    companions = value["companions"]
    exchange = companions.get("exchange")
    if (companions.get("stored_path") != "owned-inputs/template.msh"
            or type(exchange) is not dict
            or exchange != {"owned-inputs/template.msh": companions["msh"]["path"]}):
        raise Refusal("AZ child current-stream exchange differs from its producer contract")
    return {"records": value["records"], "root": value["root"],
            "result": value["result"], "policy": value["policy"],
            "cli": read(value["records"]["cli"]), "state": value["state"],
            "companions": companions, "current_exchange": dict(exchange),
            "baseline": value["baseline"], "lineage": value["lineage"]}


def lineage_custody_roots(parent):
    """Protect immutable ancestor runs and the reconstruction's original input."""
    roots = []
    lineage = parent["lineage"]
    if not isinstance(lineage, list) or not 2 <= len(lineage) <= az.MAX_LINEAGE:
        raise Refusal("AZ lineage custody is missing or unsupported")
    for position, record in enumerate(lineage):
        policy = read(record)
        expected_schema = q.SCHEMA if position == 0 else az.SCHEMA
        if policy.get("schema") != expected_schema:
            raise Refusal("AZ lineage custody has an unrelated producer")
        policy_path = q.shared.canonical(record["path"])
        attempt = q.shared.canonical(policy["attempt"]["path"]).parent
        output = q.shared.canonical(policy["output"], directory=True)
        common = Path(os.path.commonpath((str(policy_path.parent), str(attempt), str(output))))
        if (common in (Path("/"), Path("/tmp"))
                or not policy_path.is_relative_to(common / "records")
                or not attempt.is_relative_to(common / "attempts")
                or not output.is_relative_to(attempt)):
            raise Refusal("AZ ancestor dedicated run custody is ambiguous")
        roots.append(common)
        if position == 1:
            initial = exact(read(policy["parent"]), {"schema", "kind", "case", "evidence"},
                            "initial AZ lineage parent")
            if initial["schema"] != az.SCHEMA + "/parent" or initial["kind"] != "initial_reconstruction":
                raise Refusal("AZ lineage does not expose its initial reconstruction custody")
            evidence = read(initial["evidence"])
            if (evidence.get("schema") != "herrada-current-m0-search-v1/parent"
                    or evidence.get("policy") != lineage[0]):
                raise Refusal("initial reconstruction custody does not bind its lineage policy")
            reconstruction = read(evidence["result"])
            candidate = exact(reconstruction["candidate"], q.CANDIDATE_KEYS,
                              "reconstruction historical candidate")
            roots.append(q.shared.canonical(candidate["parent_root"], directory=True))
    return roots


def protect_custody(output, parent):
    """Refuse writes into, over, or around the dedicated producer run custody."""
    records = parent["records"]
    producer_policy = q.shared.canonical(records["policy"]["path"])
    attempt = q.shared.canonical(parent["policy"]["attempt"]["path"]).parent
    result = q.shared.canonical(records["result"]["path"])
    common = Path(os.path.commonpath((str(producer_policy.parent), str(attempt), str(result.parent))))
    if (common in (Path("/"), Path("/tmp"))
            or not producer_policy.is_relative_to(common / "records")
            or not attempt.is_relative_to(common / "attempts") or not result.is_relative_to(attempt)):
        raise Refusal("dedicated producer run custody is ambiguous")
    roots = [ROOT, common, attempt, result.parent,
             q.shared.canonical(parent["result"]["candidate"]["parent_root"], directory=True)]
    roots.extend(lineage_custody_roots(parent))
    artifacts = [parent["state"], parent["companions"]["msh"], parent["companions"]["geo_unrolled"],
                 parent["policy"]["case"]]
    for value in artifacts:
        path = q.shared.canonical(value["path"])
        # An input stored at a shared storage ancestor protects its exact file,
        # not the whole mount or /tmp. Dedicated input directories stay closed.
        roots.append(path if common.is_relative_to(path.parent) else path.parent)
    roots.extend(q.shared.canonical(records[key]["path"]) for key in
                 ("root_qualification", "result", "policy", "native_wait", "cli"))
    for writable in (output, output.parent):
        if any(writable.is_relative_to(protected) or protected.is_relative_to(writable) for protected in roots):
            raise Refusal("consumer output/attempt overlaps immutable producer or input custody")


def prepare(policy_record, *, component=None, environment=None):
    policy = exact(read(policy_record), POLICY_KEYS, "current m0 policy")
    q.shared.identifier(policy["action_id"])
    q.shared.check_time(policy["not_after_utc"])
    if (policy["schema"] != SCHEMA or policy["search"] != SEARCH
            or type(policy["search"].get("mode")) is not int
            or type(policy["search"].get("count")) is not int
            or type(policy["backward_error_max"]) not in (float, int)
            or not 0 < policy["backward_error_max"] <= 1e-6):
        raise Refusal("only one scalar m0 +0.001/eight-root search is supported")
    component = q.runner.component_revision(ROOT) if component is None else component
    environment = q.runner.pyoomph_revision() if environment is None else environment
    source_contract(policy, component, environment)
    case = q.model.validate_case(read(policy["case"]))
    if (case["physics"]["problem"] != "finite_gas_bubble" or case["mesh"]["template"] != q.TEMPLATE["class"]
            or any(case["tolerances"][key] != value for key, value in q.shared.GATES.items())):
        raise Refusal("case or five unchanged gates differ")
    parent = parent_contract(policy["parent"], policy["case"], case)
    if (parent["root"]["native_core_sha256"] != policy["native_core_sha256"]
            or parent["root"]["pyoomph_commit"] != policy["pyoomph_commit"]):
        raise Refusal("current consumer and producer native build differ")
    attempt = exact(read(policy["attempt"]), {"schema", "action_id", "case", "output", "runner", *q.SOURCE_KEYS},
                    "current m0 attempt")
    expected = {"schema": SCHEMA + "/attempt", "action_id": policy["action_id"], "case": policy["case"],
                "output": policy["output"], "runner": str(ROOT / DRIVER),
                **{key: policy[key] for key in q.SOURCE_KEYS}}
    if attempt != expected:
        raise Refusal("attempt identity differs")
    output = q.output_path(policy["output"])
    protect_custody(output, parent)
    identity = exact(policy["output_identity"], {"mode", "parent", "directory"}, "output identity")
    if (output.parent != Path(policy["attempt"]["path"]).parent
            or q.shared.directory_identity(output.parent) != identity["parent"]):
        raise Refusal("attempt/output parent identity differs")
    if identity["mode"] == "absent":
        if output.exists() or identity["directory"] is not None:
            raise Refusal("output already occupied")
    elif (identity["mode"] != "precreated_empty" or not output.is_dir() or any(output.iterdir())
          or q.shared.directory_identity(output, timestamps=True) != identity["directory"]):
        raise Refusal("precreated output changed")
    return {"policy_record": policy_record, "policy": policy, "case": case, "parent": parent,
            "candidate": parent["result"]["candidate"], "component": component, "environment": environment,
            "metadata_checked": True, "binary_integrity_verified": False, "native_admission": False}


def admission_for(record, d):
    admission = exact(read(record), {"schema", "policy", "reservation", "not_after_utc"}, "m0 admission")
    reservation = exact(read(admission["reservation"]), {"schema", "policy", "caps", "decoder_limits", "resources",
        "whole_allowance_reserved", "prior_expenditure", "historical_totals", "not_after_utc"}, "m0 reservation")
    for value, schema in ((admission, "/admission"), (reservation, "/reservation")):
        if value["schema"] != SCHEMA + schema or value["policy"] != d["policy_record"]:
            raise Refusal("authority does not bind this current search")
        q.shared.check_time(value["not_after_utc"])
        if datetime.fromisoformat(value["not_after_utc"]) > datetime.fromisoformat(d["policy"]["not_after_utc"]):
            raise Refusal("subordinate authority extends policy")
    q.shared.check_time(d["policy"]["not_after_utc"])
    if reservation["whole_allowance_reserved"] is not True:
        raise Refusal("whole search allowance is unbound")
    caps = exact(reservation["caps"], CAPS, "finite m0 caps")
    if any(type(value) is not int or value <= 0 for value in caps.values()):
        raise Refusal("every native/codec operation requires a positive finite cap")
    if any(caps[name] < minimum for name, minimum in LIFECYCLE_MINIMA.items()):
        raise Refusal("deterministic lifecycle/preparation allowance is underfunded")
    if any(caps[name] != 1 for name in ("eigensolve", "matrix_assembly", "factorization")):
        raise Refusal("exactly one search, matrix assembly and factorization may be reserved")
    limits = exact(reservation["decoder_limits"], {"max_encoded_bytes", "max_decoded_bytes", "max_header_bytes"},
                   "finite codec limits")
    if (any(type(value) is not int or value <= 0 for value in limits.values())
            or limits["max_header_bytes"] > limits["max_decoded_bytes"]):
        raise Refusal("codec limits are unbound")
    resources = exact(reservation["resources"], {"reservation_id", "host", "cpus", "memory_bytes"}, "resources")
    q.shared.identifier(resources["reservation_id"])
    if (not isinstance(resources["host"], str) or not resources["host"]
            or not isinstance(resources["cpus"], list) or not resources["cpus"]
            or any(type(cpu) is not int or cpu < 0 for cpu in resources["cpus"])
            or len(set(resources["cpus"])) != len(resources["cpus"])
            or type(resources["memory_bytes"]) is not int or resources["memory_bytes"] <= 0
            or any(not isinstance(reservation[key], dict) for key in ("prior_expenditure", "historical_totals"))):
        raise Refusal("resources/expenditure remain unbound")
    return admission, reservation


class Budget(q.Budget):
    def __init__(self, d, record, admission, reservation):
        super().__init__(d, record, admission, reservation)
        self.used = dict.fromkeys(CAPS, 0)
        self.ledger_created = False

    def claim_once(self):
        self.path = Path(self.d["policy"]["attempt"]["path"]).parent / ("m0-" + self.d["policy"]["action_id"] + ".spent.json")
        q.shared.exclusive(self.path, {"schema": SCHEMA + "/spent", "policy": self.d["policy_record"],
            "admission": self.admission_record, "caps": self.reservation["caps"],
            "whole_allowance_spent": True, "refunds": False})
        self.claim_created = True
        self.claim = q.record(self.path)
        self.ledger = self.path.with_suffix(".jsonl")
        fd = os.open(self.ledger, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        self.ledger_created = True
        os.close(fd)

    def debit(self, operation, units=1):
        if self.claim is None:
            raise Refusal("entry before permanent whole allowance claim")
        admission, reservation = admission_for(self.admission_record, self.d)
        if admission != self.admission or reservation != self.reservation:
            raise Refusal("finite authority changed")
        if operation not in CAPS or type(units) is not int or units < 0:
            raise Refusal("invalid operation debit")
        if units > self.reservation["caps"][operation] - self.used[operation]:
            raise Refusal("operation cap exhausted before call: " + operation)
        self.used[operation] += units
        event = {"sequence": len(self.events), "operation": operation, "units": units,
                 "used": self.used[operation], "before_call": True,
                 "at": datetime.now(UTC).isoformat().replace("+00:00", "Z")}
        fd = os.open(self.ledger, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        with os.fdopen(fd, "a") as stream:
            line = json.dumps(event, sort_keys=True) + "\n"
            if stream.write(line) != len(line):
                raise OSError("short debit ledger write; native entry was not reached")
            stream.flush()
            os.fsync(stream.fileno())
        self.events.append(event)

    def audit_records(self, *, required=False):
        records, issues = {}, {}
        for name, path in (("spent_claim", getattr(self, "path", None)), ("ledger", getattr(self, "ledger", None))):
            try:
                if path is None:
                    raise Refusal("audit path was not established")
                records[name] = q.record(q.shared.canonical(str(path)))
            except (OSError, ValueError, TypeError, AttributeError) as error:
                records[name], issues[name] = None, repr(error)
        complete = False
        if records["ledger"] is not None:
            try:
                rows = [json.loads(line) for line in Path(records["ledger"]["path"]).read_text().splitlines()]
                totals = dict.fromkeys(CAPS, 0)
                for row in rows:
                    operation, units = row["operation"], row["units"]
                    if operation not in CAPS or type(units) is not int or units < 0:
                        raise Refusal("ledger has invalid debit units or operation")
                    totals[operation] += units
                complete = (self.ledger_created and rows == self.events and totals == self.used
                            and all(row.get("at", "").endswith("Z") for row in rows))
                if not complete:
                    issues["ledger_completeness"] = "ledger events/totals differ from spent lifecycle debits"
            except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
                issues["ledger_completeness"] = repr(error)
        spent_unchanged = records["spent_claim"] is not None and records["spent_claim"] == self.claim
        result = {**records, "ledger_complete": complete, "spent_claim_unchanged": spent_unchanged,
                  "audit_unavailable_or_incomplete": issues}
        if required and (not complete or not spent_unchanged):
            raise Refusal("exact complete spent/ledger audit evidence is unavailable")
        return result


@contextmanager
def finite_guards(problem_type, bulk_types, ode_type, meshstate, backend):
    """This consumer owns its eigen entry; the producer's guard stays unchanged."""
    denied = []

    def deny(name):
        def call(*args, **kwargs):
            denied.append(name)
            raise Refusal("forbidden current-search operation: " + name)
        return call

    allowed = {"solve_eigenproblem": "eigensolve", "actions_before_eigen_solve": "eigen_prepare",
               "assemble_eigenproblem_matrices": "matrix_assembly",
               "setup_forced_zero_dof_list_for_eigenproblems": "eigen_prepare"}
    with ExitStack() as stack:
        for name in q.FORBIDDEN:
            if hasattr(problem_type, name) and name not in allowed:
                stack.enter_context(q.patched(problem_type, name, deny(name)))
        for name, operation in {**allowed, "initialise": "initialise", "load_state": "load_state",
                "save_state": "save_state", "_snapshot_state": "snapshot", "get_residuals": "get_residuals",
                "setup_pinning": "bc_calls", "reapply_boundary_conditions": "bc_calls"}.items():
            original = getattr(problem_type, name)

            def call(problem, *args, _name=name, _op=operation, _original=original, **kwargs):
                if _name in allowed and backend.mode != "eigen":
                    return deny(_name)(problem, *args, **kwargs)
                if _name == "solve_eigenproblem" and (args != (8,) or kwargs != {
                        "shift": 0.001, "azimuthal_m": 0, "quiet": True, "sort": False}):
                    return deny("non-scalar-or-alternate-search")(problem)
                backend.budget.debit(_op)
                if _name == "assemble_eigenproblem_matrices":
                    try:
                        result = _original(problem, *args, **kwargs)
                    except BaseException:
                        backend.assembly_failed = True
                        backend.handler_restored = "UNESTABLISHED_ON_EXCEPTION"
                        raise
                    backend.handler_restored = "SOURCE_SUPPORTED_ON_SUCCESS; direct identity UNOBSERVED"
                    return result
                if _name == "setup_forced_zero_dof_list_for_eigenproblems":
                    result = _original(problem, *args, **kwargs)
                    if any(not isinstance(value, str) or not value for value in result):
                        raise Refusal("m0 selector stage returned non-field selectors")
                    backend.forced_zero_selectors = sorted(result)
                    return result
                return _original(problem, *args, **kwargs)
            stack.enter_context(q.patched(problem_type, name, call))
        original = problem_type._define_state_file
        stack.enter_context(q.patched(problem_type, "_define_state_file",
            lambda p, state, **kw: backend.coverage.define(original, p, state, **kw)))
        original_apply = problem_type._apply_interface_states
        stack.enter_context(q.patched(problem_type, "_apply_interface_states",
            lambda p: backend.coverage.apply(original_apply, p)))
        original_bulk = meshstate.load_mesh_state
        stack.enter_context(q.patched(meshstate, "load_mesh_state",
            lambda mesh, state: backend.coverage.bulk(original_bulk, mesh, state)))
        for cls in (*bulk_types, ode_type):
            original_mesh = cls._define_state_file

            def observe(mesh, state, _original=original_mesh, **kw):
                return backend.coverage.mesh(_original, mesh, state, **kw)
            stack.enter_context(q.patched(cls, "_define_state_file", observe))
            if cls is ode_type:
                continue
            for name, operation in (("unrefine_uniformly", "replay_unrefine"),
                                    ("refine_selected_elements_by_index", "replay_refine")):
                original_replay = getattr(cls, name)

                def replay(mesh, *args, _op=operation, _original=original_replay, **kw):
                    if backend.mode not in {"load", "restore"}:
                        return deny(_op)(mesh)
                    backend.budget.debit(_op)
                    return _original(mesh, *args, **kw)
                stack.enter_context(q.patched(cls, name, replay))
        yield
        if denied:
            raise Refusal("a forbidden route was attempted and swallowed")


def compatible_signature(current, parent):
    """Only the explicitly path-dependent raw wrapper hash may differ."""
    current, parent = copy.deepcopy(current), copy.deepcopy(parent)
    for value in (current, parent):
        value["serialized_state"].pop("sha256")
    if current != parent:
        raise Refusal("fresh reload differs in physical arrays, histories, layout, pins or controls")


def audit_zero_manipulator(solver, selectors, stock_type, *, applied=False):
    """Audit stock field selectors separately from their actual equation slots."""
    if solver.real_contribution != "" or solver.imag_contribution is not None:
        raise Refusal("m0 selector audit requires the real base residual")
    if (not isinstance(selectors, list) or any(not isinstance(value, str) or not value for value in selectors)
            or len(selectors) != len(set(selectors))
            or any(value.startswith(("globals/", "gas_volume/")) for value in selectors)):
        raise Refusal("m0 field selector metadata is invalid or forces a global")
    manipulators = solver.matrix_manipulators
    if not selectors:
        if manipulators:
            raise Refusal("custom or unexpected m0 matrix manipulator")
        return {"field_selectors": [], "resolved_equation_indices": [], "stock_noop": False}
    if (len(manipulators) != 1 or type(manipulators[0]) is not stock_type
            or set(manipulators[0].doflist) != set(selectors)
            or manipulators[0].problem is not solver.problem):
        raise Refusal("m0 matrix manipulator type, owner or selectors changed")
    manipulator = manipulators[0]
    # The pinned resolver skips strongly pinned dofs (negative eqn numbers).
    actual = manipulator._resolve_zeromap()
    if not isinstance(actual, set) or any(type(index) is not int or index < 0 for index in actual) or actual:
        raise Refusal("m0 selectors resolve to actual forced equation slots")
    if applied and manipulator.zeromap != actual:
        raise Refusal("applied m0 zero map differs from the audited equation resolution")
    return {"field_selectors": selectors.copy(), "resolved_equation_indices": [], "stock_noop": True}


def inspect_pencil(A, M, values, vectors, types, names, globals_, tolerance):
    """Evaluate every returned pair against A=-dR/du and M=dR/dudt."""
    import numpy as np
    from scipy.sparse.linalg import norm

    n = A.shape[0]
    if (A.shape != (n, n) or M.shape != A.shape or n <= 0
            or not np.isfinite(A.data).all() or not np.isfinite(M.data).all()
            or not M.nnz or np.asarray(types).shape != (n,) or np.asarray(types).dtype.kind not in "iu"
            or not names or len(names) != len(set(names)) or np.any(np.asarray(types) < 0)
            or np.any(np.asarray(types) >= len(names))
            or set(globals_) != {"globals/U", "gas_volume/pressure"}
            or len(set(globals_.values())) != 2
            or any(type(index) is not int or not 0 <= index < n for index in globals_.values())):
        raise Refusal("invalid current pencil, labels or global incidence")
    for name, index in globals_.items():
        row, column = A.getrow(index), A.getcol(index).tocoo()
        if (names[int(types[index])] != name or not np.any((row.indices != index) & (row.data != 0))
                or not np.any((column.row != index) & (column.data != 0))):
            raise Refusal("current coupled global row/column is missing")
    values, vectors = np.asarray(values), np.asarray(vectors)
    if values.ndim != 1 or len(values) > 8 or vectors.shape != (len(values), n):
        raise Refusal("returned eigenpair dimensions/count differ")
    norm_a, norm_m = float(norm(A, 1)), float(norm(M, 1))
    if not np.isfinite(norm_a + norm_m):
        raise Refusal("pencil norm overflows finite arithmetic")
    roots = []
    for index, (value, vector) in enumerate(zip(values, vectors, strict=True)):
        reasons = []
        finite = np.isfinite(value) and np.isfinite(vector).all()
        eta = None
        mass = None
        if not finite:
            reasons.append("nonfinite returned pair")
        elif not np.linalg.norm(vector):
            reasons.append("zero returned vector")
        else:
            mass = float(np.linalg.norm(M @ vector))
            denominator = (norm_a + abs(value) * norm_m) * np.linalg.norm(vector)
            eta = float(np.linalg.norm(A @ vector - value * (M @ vector)) / denominator) if denominator else None
            if not mass:
                reasons.append("zero mass action; finite dynamic identity unestablished")
            if eta is None or not np.isfinite(eta) or eta > tolerance:
                reasons.append("current-pencil backward residual exceeds declared bound")
        roots.append({"index": index, "real": q.diagnostic_value(float(value.real)),
            "imag": q.diagnostic_value(float(value.imag)), "angular_frequency_code": q.diagnostic_value(float(value.imag)),
            "backward_error": q.diagnostic_value(eta), "mass_action_l2": mass,
            "accepted_current_pair": not reasons, "rejection_reasons": reasons})
    support_rows = np.flatnonzero(np.diff(M.indptr))
    return {"n": n, "A_nnz": int(A.nnz), "M_nnz": int(M.nnz),
            "mass_supported_rows": support_rows.tolist(), "mass_supported_columns": np.unique(M.indices).tolist(),
            "globals": globals_, "roots": roots, "returned_count": len(roots), "requested_count": 8,
            "search_radius_returned": max((abs(complex(v) - 0.001) for v in values if np.isfinite(v)), default=None),
            "search_disc_complete": False, "raw_J_convention": "dR/du", "eigen_A_convention": "A=-raw_J",
            "labels": list(names), "semantic_structural_key_bijection": "UNESTABLISHED", **NONCLAIMS}


def capture_solver_type(base_type, outer, budget, stock_type):
    """Build the actual capture adapter without importing a native solver."""
    class CaptureSolver(base_type):
        def solve(inner, neval, *args, **kwargs):
            if neval != 8 or inner.problem.ndof() <= 10:
                raise Refusal("this consumer requires the scalar eight-root Arnoldi path")
            return super().solve(neval, *args, **kwargs)

        def get_J_M_n_and_type(inner):
            if outer.capture is not None:
                raise Refusal("a second pencil assembly is forbidden")
            if inner.imag_contribution is not None or inner.real_contribution != "":
                raise Refusal("m0 search must use the unmodified real base residual")
            budget.debit("coverage_calls")
            audit_zero_manipulator(inner, outer.forced_zero_selectors, stock_type)
            A, M, n, complex_ = super().get_J_M_n_and_type()
            budget.debit("coverage_calls")
            outer.selector_audit = audit_zero_manipulator(inner, outer.forced_zero_selectors, stock_type, applied=True)
            outer.forced_zero = outer.selector_audit["resolved_equation_indices"]
            if outer.capture is not None or complex_ or A.shape != (n, n) or M.shape != (n, n):
                raise Refusal("unexpected second, complex or distributed pencil")
            budget.debit("matrix_values", 2 * (A.nnz + M.nnz) + len(A.indptr) + len(M.indptr))
            outer.capture = (A.copy(), M.copy())
            return A, M, n, complex_

        def _make_operator(inner, *args, **kwargs):
            budget.debit("factorization")
            return super()._make_operator(*args, **kwargs)
    return CaptureSolver


def array_fingerprint(value):
    import numpy as np
    value = np.asarray(value)
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.tobytes()).hexdigest()}


def verify_restored_arrays(arrays, baseline):
    names = {"base_free_dofs": "free_dofs", "base_position_mask": "positional_dof_mask",
        "base_pinned_values": "pinned_values_with_positions", "interface_z": "interface_z", "interface_r": "interface_r"}
    if set(arrays) != set(names) or any(array_fingerprint(arrays[key]) != baseline["arrays"][name]
                                       for key, name in names.items()):
        raise Refusal("restored-base arrays differ from their exact baseline fingerprints")


class NativeBackend(q.NativeBackend):
    """Own construction and finite eigen context; producer helpers remain closed."""
    @contextmanager
    def session(self, d, output, budget):
        self.runtime_fence = q.runtime_fences(budget.reservation["resources"])
        if self.runtime_fence != self.preflight_fence:
            raise Refusal("runtime fences changed before native entry")
        budget.debit("construct")
        from pyoomph.generic.mpi import get_mpi_nproc
        from pyoomph.meshes import mesh as meshes
        from pyoomph.meshes import meshstate
        from pyoomph.solvers.generic import EigenMatrixSetDofsToZero
        from pyoomph.solvers.spectra import SpectraEigenSolver

        from runners.extract_paper_port import _clear_completed_failure_frames, preserving_context

        if get_mpi_nproc() not in (0, 1):
            raise Refusal("the current m0 consumer requires one serial process")
        self.budget, self.coverage, self.mode = budget, q.Coverage(budget, meshstate), "construct"
        self.assembly_failed, self.handler_restored, self.capture = False, None, None
        self.forced_zero_selectors, self.forced_zero = None, None
        self.stock_zero_type = EigenMatrixSetDofsToZero
        CaptureSolver = capture_solver_type(SpectraEigenSolver, self, budget, EigenMatrixSetDofsToZero)

        problem_type = q.model._native_problem_types()[0]
        with finite_guards(problem_type, (meshes.MeshFromTemplate1d, meshes.MeshFromTemplate2d,
                           meshes.MeshFromTemplate3d), meshes.ODEStorageMesh, meshstate, self):
            problem = q.model.build_problem(d["case"], initial_bond=d["case"]["physics"]["bond"])
            with preserving_context(problem):
                try:
                    problem.set_output_directory(str(output))
                    problem.set_linear_solver("superlu")
                    problem.set_c_compiler("system")
                    problem.initial_adaption_steps, problem.project_initial_conditions = 0, False
                    problem.setup_for_stability_analysis(azimuthal_stability=True, analytic_hessian=False)
                    solver = CaptureSolver(problem)
                    solver.max_retries, solver.use_pardiso = 0, False
                    solver.exploit_proven_symmetry = False
                    problem.set_eigensolver(solver)
                    problem.initialise()
                    if problem.is_distributed() or problem.get_custom_assembler() is not None:
                        raise Refusal("distributed or custom assembly is unsupported")
                    yield problem
                except BaseException as error:
                    _clear_completed_failure_frames(error)
                    raise

    def search(self, problem):
        import numpy as np

        self.mode = "eigen"
        try:
            problem.actions_before_eigen_solve(force_reassign_eqs=True)
            values, vectors = problem.solve_eigenproblem(8, shift=0.001, azimuthal_m=0, quiet=True, sort=False)
            if self.capture is None:
                raise Refusal("solver did not expose the pencil it consumed")
            self.budget.debit("eigenvector_values", int(np.asarray(vectors).size))
            types, names = problem.get_dof_description()
            globals_ = {}
            for domain, field in (("globals", "U"), ("gas_volume", "pressure")):
                element = problem.get_ode(domain).get_element()
                _, indices = element._ode_elem_to_numpy()
                globals_[domain + "/" + field] = int(element.internal_data_pt(indices[field]).eqn_number(0))
            self.budget.debit("coverage_calls")
            audit = audit_zero_manipulator(problem.get_eigen_solver(), self.forced_zero_selectors,
                                          self.stock_zero_type, applied=True)
            if self.forced_zero != [] or audit != self.selector_audit:
                raise Refusal("m0 has unexpected forced-zero or custom matrix manipulators")
            basis_arrays = self.base_arrays(problem)
            layout_digest = hashlib.sha256(json.dumps(list(names), separators=(",", ":")).encode()
                + np.asarray(types, dtype="<i8").tobytes()).hexdigest()
            return {"A": self.capture[0], "M": self.capture[1], "values": np.asarray(values).copy(),
                    "vectors": np.asarray(vectors).copy(), "types": np.asarray(types).copy(),
                    "names": list(names), "globals": globals_, "forced_zero_set": self.forced_zero,
                    "forced_zero_selector_audit": audit,
                    "eigen_basis_arrays": basis_arrays, "eigen_type_name_digest": layout_digest,
                    "solver_internal_filter": "Spectra may omit unresolved/infinite transformed Ritz values; no completeness claim"}
        finally:
            self.mode = "observe"

    def snapshot(self, problem):
        saved = super().snapshot(problem)
        saved["eigen_caches"] = {name: copy.deepcopy(getattr(problem, name)) for name in CACHES}
        saved["mode_value"] = problem._azimuthal_mode_param_m.value
        solver = problem.get_eigen_solver()
        saved["solver_visible"] = {"container": solver.matrix_manipulators,
            "members": tuple(solver.matrix_manipulators), "real": solver.real_contribution,
            "imag": solver.imag_contribution,
            "diagnostics": {name: (hasattr(solver, name), copy.deepcopy(getattr(solver, name, None)))
                for name in ("last_symmetry_decision", "last_symmetry_decision_reason", "last_assembly_was_complex")}}
        return saved

    def base_arrays(self, problem):
        import numpy as np

        self.budget.debit("coverage_calls")
        dofs, positions = problem.get_current_dofs()
        z, r = problem.interface_polyline()
        arrays = {"base_free_dofs": np.asarray(dofs), "base_position_mask": np.asarray(positions),
                  "base_pinned_values": np.asarray(problem.get_current_pinned_values(True)),
                  "interface_z": np.asarray(z), "interface_r": np.asarray(r)}
        self.budget.debit("storage_values", sum(value.size for value in arrays.values()))
        return {name: value.copy() for name, value in arrays.items()}

    def restore(self, problem, saved):
        for name, value in saved["eigen_caches"].items():
            setattr(problem, name, copy.deepcopy(value))
        problem._azimuthal_mode_param_m.value = saved["mode_value"]
        super().restore(problem, saved)
        if "solver_visible" in saved:
            solver, original = problem.get_eigen_solver(), saved["solver_visible"]
            if solver.matrix_manipulators is not original["container"]:
                raise Refusal("consumer solver manipulator container changed")
            # Restore consumer-owned configuration only after the stock stage was
            # audited and used; selectors and actual zero map stay in the result.
            solver.matrix_manipulators[:] = original["members"]
            solver.real_contribution, solver.imag_contribution = original["real"], original["imag"]
            for name, (present, value) in original.get("diagnostics", {}).items():
                if present:
                    setattr(solver, name, copy.deepcopy(value))
                elif hasattr(solver, name):
                    delattr(solver, name)
        import numpy as np
        if any(not np.array_equal(getattr(problem, name), value) for name, value in saved["eigen_caches"].items()):
            raise Refusal("one of four Python eigen caches was not restored")
        if self.assembly_failed:
            raise Refusal("assembly-exception handler restoration is unestablished")


def publish_arrays(custody, arrays, budget, deadline):
    import numpy as np

    if any(not isinstance(value, np.ndarray) or value.dtype.hasobject or value.dtype.kind not in "biufc"
           for value in arrays.values()):
        raise Refusal("array artifacts require numeric non-pickled storage")
    allowance = sum(value.nbytes for value in arrays.values()) + 4096 * (len(arrays) + 1)
    budget.debit("output_bytes", allowance)
    custody.verify()
    name, temporary = "current-m0.npz", ".current-m0.npz.pending"
    status = {"temporary": temporary, "temporary_complete": False, "publication_attempted": False,
              "published": False, "directory_fsync_completed": False, "identity_verified_after": False}
    custody.publications[name] = status
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=custody.fd)
    with os.fdopen(fd, "wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
        if os.fstat(stream.fileno()).st_size > allowance:
            raise Refusal("array output exceeds its reserved byte allowance")
    status["temporary_complete"] = True
    q.shared.check_time(deadline)
    custody.verify()
    status.update(publication_attempted=True, published=None)
    try:
        q.atomic_publish(custody.fd, temporary, name)
    except FileExistsError:
        status["published"] = False
        raise
    status["published"] = True
    os.fsync(custody.fd)
    status["directory_fsync_completed"] = True
    custody.verify()
    status["identity_verified_after"] = True
    return q.record(custody.path / name)


def execute(d, admission_record, *, command, backend=None):
    if prepare(d["policy_record"]) != d:
        raise Refusal("prepared current search changed")
    if command != command_for(d, admission_record):
        raise Refusal("consumed command differs")
    admission, reservation = admission_for(admission_record, d)
    backend = NativeBackend() if backend is None else backend
    fence = backend.preflight(reservation["resources"])
    q.require_atomic_publication()
    parent = d["parent"]
    for value in (parent["state"], parent["companions"]["msh"], parent["companions"]["geo_unrolled"], parent["cli"]["stdout"]):
        q.shared.bound(value)
    transcript = Path(parent["cli"]["stdout"]["path"]).read_text().splitlines()
    if not transcript or json.loads(transcript[-1]) != parent["cli"]["ack"]:
        raise Refusal("raw producer stdout does not match its CLI acknowledgement")
    if (q.runner.state_mesh_references(Path(parent["state"]["path"])) != list(parent["current_exchange"])
            or q.runner.state_bc_cache_marker(Path(parent["state"]["path"])) != d["candidate"]["bc_marker"]):
        raise Refusal("current stream template spelling or literal BC marker differs")
    if os.getpid() == parent["root"].get("native_pid"):
        raise Refusal("consumer must reload in a different OS process")
    output = q.output_path(d["policy"]["output"])
    deadline = min((d["policy"]["not_after_utc"], admission["not_after_utc"], reservation["not_after_utc"]),
                   key=datetime.fromisoformat)
    budget = Budget(d, admission_record, admission, reservation)
    directory = q.DirectoryCustody.open(output.parent, d["policy"]["output_identity"]["parent"])
    custody, snapshot, restored, observation = None, None, False, {}
    try:
        budget.claim_once()
        custody = q.claim_output(output, d["policy"]["output_identity"], {"schema": "pyoomph-runner-manifest-v1",
            "kind": SCHEMA, "case_file": d["policy"]["case"]["path"], "case_sha256": d["policy"]["case"]["sha256"],
            "case_path": d["policy"]["case"]["path"], "case_id": d["case"]["case_id"],
            "case_fields_used": q.model.CASE_FIELDS_USED, "units": "nondimensional (sigma=mu_liquid=R0=1)",
            "nondimensionalization": d["case"]["nondimensionalization"], "azimuthal_stability": True,
            "argv": command, "runner_path": str(ROOT / DRIVER), "runner_sha256": d["policy"]["driver_sha256"],
            "runner": {"path": str(ROOT / DRIVER), "sha256": d["policy"]["driver_sha256"]},
            "component_commit": d["component"]["head"], "component": d["component"], "pyoomph": d["environment"],
            "policy": d["policy_record"], "parent": d["policy"]["parent"], "preflight_runtime_fence": fence}, directory)
        custody.exclusive("progress.jsonl", {"schema": SCHEMA + "/progress", "event": "start",
            "timestamp": datetime.now(UTC).isoformat(), "stage": "owned_output_claimed_before_input_staging",
            "case": d["policy"]["case"], "policy": d["policy_record"], "native_qualified": False},
            jsonl=True, not_after_utc=deadline)
        startup = q.record(output / "progress.jsonl")
        startup_receipt = copy.deepcopy(custody.publications["progress.jsonl"])
        source = {"candidate": {"state": parent["state"], "companions": {
            "msh": parent["companions"]["msh"], "geo_unrolled": parent["companions"]["geo_unrolled"],
            "stored_path": next(iter(parent["current_exchange"]))}}}
        owned = q.copy_inputs(source, output / "owned-inputs")
        with backend.session(d, output / "solver", budget) as problem:
            if backend.runtime_fence != fence:
                raise Refusal("runtime fences changed after startup")
            coverage = backend.load(problem, d, Path(owned["state"]["path"]), owned)
            baseline = backend.signature(problem)
            compatible_signature(baseline, parent["baseline"])
            snapshot = backend.snapshot(problem)
            primary, before = None, None
            try:
                compliance = backend.compliance(problem)
                if backend.signature(problem) != baseline:
                    raise Refusal("current-model compliance changed the baseline")
                before = backend.measures(problem, d["case"])
                q.raw_checks(before, d["case"])
                if backend.signature(problem) != baseline:
                    raise Refusal("raw measurement changed the loaded state")
                bank = backend.search(problem)
                observation["returned_roots_unvalidated"] = [{"index": i,
                    "real": q.diagnostic_value(float(value.real)), "imag": q.diagnostic_value(float(value.imag))}
                    for i, value in enumerate(bank["values"])]
                summary = inspect_pencil(bank["A"], bank["M"], bank["values"], bank["vectors"],
                    bank["types"], bank["names"], bank["globals"], d["policy"]["backward_error_max"])
                if summary["n"] != baseline["layout"]["ndof"]:
                    raise Refusal("m0 eigen preparation changed the current base DOF count")
                observation.update({"before": before, "coverage": coverage, "compliance": compliance,
                               "search": summary, "solver_internal_filter": bank["solver_internal_filter"],
                               "forced_zero_selector_audit": bank["forced_zero_selector_audit"],
                               "current_baseline": baseline,
                               "eigen_basis_type_name_digest": bank["eigen_type_name_digest"],
                               "eigen_to_restored_equation_identity": "UNESTABLISHED",
                               "assembly_handler_restoration": getattr(backend, "handler_restored", "UNOBSERVED")})
            except BaseException as error:  # noqa: BLE001 - restoration must preserve interrupts.
                primary = error
                if "search" not in observation:
                    observation["returned_bank_rejection_reason"] = repr(error)
            finally:
                try:
                    if isinstance(primary, (KeyboardInterrupt, SystemExit)):
                        raise Refusal("restoration skipped after interrupt; current state unqualified")
                    backend.restore(problem, snapshot)
                    restored = backend.signature(problem) == baseline
                    if not restored:
                        raise Refusal("current physical/serialized/visible state restoration failed")
                    after = backend.measures(problem, d["case"])
                    q.raw_checks(after, d["case"])
                    if before is not None and after != before:
                        raise Refusal("restored five raw observables differ")
                    if backend.signature(problem) != baseline:
                        raise Refusal("post-restoration measurement changed current state")
                    observation["after"] = after
                    observation["current_process"] = backend.process_evidence(snapshot)
                except BaseException as error:  # noqa: BLE001 - retain the primary failure.
                    if primary is None:
                        primary = error
                    else:
                        primary.add_note("restoration failed: " + repr(error))
                finally:
                    backend.release_snapshot(snapshot)
            if primary is not None:
                raise primary
            import numpy as np
            A, M = bank["A"], bank["M"]
            globals_ = list(bank["globals"].values())
            arrays = {"A_data": A.data, "A_indices": A.indices, "A_indptr": A.indptr,
                "M_data": M.data, "M_indices": M.indices, "M_indptr": M.indptr,
                "eigenvalues": bank["values"], "eigenvectors": bank["vectors"], "dof_types": bank["types"],
                "global_A_rows": A[globals_, :].toarray(), "global_A_columns": A[:, globals_].toarray(),
                "global_M_rows": M[globals_, :].toarray(), "global_M_columns": M[:, globals_].toarray(),
                "mass_action": np.asarray((M @ bank["vectors"].T).T)}
            restored_arrays = backend.base_arrays(problem)
            verify_restored_arrays(restored_arrays, baseline)
            arrays.update({"restored_base_" + name.removeprefix("base_"): value for name, value in restored_arrays.items()})
            arrays.update({"eigen_basis_" + name.removeprefix("base_"): value for name, value in bank["eigen_basis_arrays"].items()})
            artifact = publish_arrays(custody, arrays, budget, deadline)
        all_returned = observation["search"]["returned_count"] == SEARCH["count"]
        pairs_pass = all_returned and all(
            root["accepted_current_pair"] for root in observation["search"]["roots"])
        audit = budget.audit_records(required=True)
        result = {"schema": SCHEMA + "/result", "native_qualified": pairs_pass, "search_observation": observation,
            "all_requested_roots_returned": all_returned, "returned_count": observation["search"]["returned_count"],
            "requested_count": SEARCH["count"], "missing_root_cause": None if all_returned else "UNKNOWN",
            "parent": d["policy"]["parent"], "producer_source": PRODUCER, "consumer_source": d["component"],
            "policy": d["policy_record"], "admission": admission_record, "startup": startup,
            "startup_publication_receipt": startup_receipt, "arrays": artifact,
            "array_publication_receipt": copy.deepcopy(custody.publications["current-m0.npz"]),
            "full_physical_serialized_visible_restoration": restored, "lifecycle_debits": budget.used,
            **audit,
            "whole_allowance_spent": True, "refunds": False, "process_pid": os.getpid(),
            "assembly_artifacts": "Native J/M caches newly created; no public pointer restoration API; lifetime ends at consumer process teardown",
            "artifact_status": "candidate_pending_successful_return_and_process_exit", **NONCLAIMS}
        source_contract(d["policy"], q.runner.component_revision(ROOT), q.runner.pyoomph_revision())
        parent_contract(d["policy"]["parent"], d["policy"]["case"], d["case"])
        custody.exclusive("current-m0-result.json", result, not_after_utc=deadline,
                          bound_records=(startup, artifact, parent["state"], parent["companions"]["msh"],
                              parent["companions"]["geo_unrolled"], parent["cli"]["stdout"],
                              owned["state"], owned["msh"], owned["geo_unrolled"], audit["spent_claim"], audit["ledger"]))
        result["publication_receipt"] = copy.deepcopy(custody.publications["current-m0-result.json"])
        return result
    except BaseException as error:
        if budget.claim_created:
            failure = q.diagnostic_value({"schema": SCHEMA + "/failure", "native_qualified": False,
                "error": repr(error), "notes": getattr(error, "__notes__", []), "observations": observation,
                "physical_visible_restoration_observed": restored, "lifecycle_debits": budget.used,
                **budget.audit_records(),
                "whole_allowance_spent": True, "refunds": False,
                "output_publications": custody.publications if custody is not None else {}})
            try:
                if custody is None:
                    raise Refusal("owned output was not acknowledged")
                custody.exclusive("current-m0-failure.json", failure)
            except (ValueError, OSError, TypeError):
                try:
                    directory.exclusive(budget.path.stem + ".failure.json", failure, named=False)
                except (ValueError, OSError, TypeError) as cleanup:
                    error.add_note("failure publication unavailable: " + repr(cleanup))
        raise
    finally:
        if custody is not None:
            custody.close()
        directory.close()


def command_for(d, admission):
    return [sys.executable, str(ROOT / DRIVER), d["policy"]["case"]["path"], "--out", d["policy"]["output"],
        "--policy", d["policy_record"]["path"], "--policy-sha256", d["policy_record"]["sha256"],
        "--admission", admission["path"], "--admission-sha256", admission["sha256"], "--execute"]


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("case")
    for name in ("out", "policy", "policy-sha256"):
        parser.add_argument("--" + name, required=True)
    for name in ("admission", "admission-sha256"):
        parser.add_argument("--" + name)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--execute", action="store_true")
    try:
        for flag in ("--out", "--policy", "--policy-sha256", "--admission", "--admission-sha256", "--check", "--execute"):
            if arguments.count(flag) > 1 or any(item.startswith(flag + "=") for item in arguments):
                raise Refusal("controls require unique exact spellings")
        options = parser.parse_args(arguments)
        d = prepare({"path": options.policy, "sha256": options.policy_sha256})
        if options.case != d["policy"]["case"]["path"] or options.out != d["policy"]["output"]:
            raise Refusal("CLI case/output differ from consumed policy")
        if options.check:
            if options.admission is not None or options.admission_sha256 is not None:
                raise Refusal("metadata check grants no admission")
            print(json.dumps({"metadata_checked": True, "binary_integrity_verified": False, "native_admission": False}))
            return 0
        admission = {"path": options.admission, "sha256": options.admission_sha256}
        result = execute(d, admission, command=[sys.executable, str(ROOT / DRIVER), *arguments])
        print(json.dumps({"schema": SCHEMA + "/ack", "native_qualified": result["native_qualified"],
                          "all_requested_roots_returned": result["all_requested_roots_returned"],
                          "returned_count": result["returned_count"], "requested_count": result["requested_count"],
                          "publication_receipt": result["publication_receipt"], "acceptance_requires_process_exit_zero": True}))
        return 0 if result["native_qualified"] else 1
    except (ValueError, OSError, TypeError, KeyError, RuntimeError, AttributeError) as error:
        print("current m0 search refused: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
