"""A same-parent current m=+1 right and Hermitian-adjoint search.

Metadata checks grant no execution. Native entry requires separately bound
finite settings, resources, decoder, getter, matvec and output allowances.
Returned pairs describe a computed bank, with no completeness or physical-mode
claim. The current m0 interface incidence is a separate, absent evidence role.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runners import paper_current_m0_spectrum as anchor
from runners import paper_stationary_reconstruction as q
from runners import paper_m1_fixed_two_pass as fixed

SCHEMA = "herrada-current-m1-search-fixed-two-pass-v1"
ALGORITHM = fixed.CONTRACT
DRIVER = "runners/paper_current_m1_spectrum.py"
BASE = "6fc1dae26a59fed29d53c90ec413c9e8dd351126"
CORE = "820b3a5d53007d436655c18ceec16634285ba806d8778bb6dc4b09703456e377"
DELTAS = {DRIVER: "M", "runners/paper_m1_fixed_two_pass.py": "A",
          "tests/test_paper_current_m1_spectrum.py": "M",
          "tests/test_paper_current_m1_spectrum_execution.py": "M",
          "tests/test_paper_m1_fixed_two_pass.py": "A"}
PATHS = set(DELTAS)
UNCHANGED = {q.DRIVER: "1c4378b7b48e375404235c71f83d5bcdaa4004f9606a3d266252c12eb2cf782b",
    anchor.DRIVER: "c8b44769d9e941e7ad4490d9967d4fb235aa8262864c70d3ed31d07fa0cb3519",
    "runners/paper_current_az_ca_step.py": "3dd042322e992d0c9dbb0ca8166e21cc12ccb98cddcf52f4a500059a621ab8b7",
    "problems/paper_bubble.py": "2fc3f97d45e4c4079979c663ee4d36b21088b7b13f6b8fa5b4417580f89b68ee"}
SEARCH = {"mode": 1, "shift": 0.001, "count": 8}
CONTRIBUTIONS = ("real_contrib_azimuthal_stability", "imag_contrib_azimuthal_stability")
Refusal = q.Refusal
CACHES = anchor.CACHES
CAPS = q.CAPS | fixed.CAPS | {"eigensolve", "eigen_prepare", "matrix_assembly", "factorization",
    "matrix_values", "eigenvector_values", "matvec", "output_bytes", "map_getter_calls", "map_bytes"}
# Successful direct sequence: baseline 1 + snapshot signatures 2 + compliance
# signatures 2 + compliance/raw preservation 2 + map preservation 2 + adjoint
# preservation 2 + q.restore signature 1 + restored preservation 2 = 14.
# Each signature saves one snapshot; q.snapshot saves one additional snapshot.
# Each a186 _snapshot_state calls save_state once. Two native loads include
# baseline restoration; scalar m1 has two preparation hooks and one zero setup.
# Coverage, BC, topology, storage and decoder work also depend on the actual
# meshes and histories; these minima are necessary, never a full native quote.
# Each fixed role needs one precision/setup check; eight qualifying own-left
# gates need another check and two auxiliary products per requested root.
LIFECYCLE_MINIMA = {"construct": 1, "initialise": 1, "load_state": 2, "restore": 1,
    "measure_calls": 2, "get_residuals": 2, "signature_calls": 14,
    "snapshot": 15, "save_state": 15, "eigen_prepare": 3,
    "precision_contract_checks": 2, "auxiliary_checks": 2 + SEARCH["count"],
    "auxiliary_matvecs": 2 * SEARCH["count"]}
# Two phase meshes, each with at least one three-node line, require at least
# 114 map getters, including six raw local-coordinate and six nvalue getters.
# The nodal scan contributes at least one nvalue getter per local node; its
# per-value is_hanging calls depend on actual storage and are not assumed here.
# Two stock row audits each resolve at least the two globals and their union.
# Actual fields, recursive meshes, constraints and selectors increase this
# lower bound; parent storage and the complex basis still need an inventory.
NATIVE_GETTER_MINIMUM = 6 + 2 * (4 + 1) + 2 * (1 + 15 * 3 + 3) + 2 * (2 + 1)
POLICY_KEYS = {"schema", "action_id", "parent", "case", "attempt", "output", "output_identity",
    "not_after_utc", "search", "backward_error_max", "pairing_relative_max", "solver_settings", *q.SOURCE_KEYS}
NONCLAIMS = {**anchor.NONCLAIMS, "m0_interface_map_present": False,
    "forward_error_bound": False, "physical_sensitivity_qualified": False,
    "fixed_positive_m_conjugate_pairing_assumed": False}


def exact(value, keys, role):
    return q.shared.exact(value, keys, role)


def source_contract(policy, component, environment):
    """Bind the exact isolated fixed-two-pass delta from the frozen consumer."""
    q.runner.require_clean_source(component)
    q.runner.require_pinned_environment(environment)
    if any(not Path(module.__file__).resolve().is_relative_to(ROOT) for module in
           (anchor, q, q.model, q.shared, q.corner, q.final, q.runner, fixed)):
        raise Refusal("foreign-checkout helper import")
    if component != q.runner.component_revision(ROOT):
        raise Refusal("live consumer source changed")
    head = component["head"]
    changes = q.runner._git(ROOT, "diff", "--no-renames", "--no-ext-diff", "--no-textconv",
                            "--name-status", BASE, head)
    if q.runner._git(ROOT, "merge-base", "--is-ancestor", BASE, head) is None or changes is None:
        raise Refusal("current source ancestry is unestablished")
    rows = [line.split("\t") for line in changes.decode().splitlines()]
    if (len(rows) != len(DELTAS) or any(len(row) != 2 or DELTAS.get(row[1]) != row[0] for row in rows)
            or {row[1] for row in rows} != PATHS):
        raise Refusal("current m1 consumer requires exactly its fixed-two-pass delta from the frozen consumer")
    for name in PATHS | set(UNCHANGED):
        data = (ROOT / name).read_bytes()
        if q.runner._git(ROOT, "show", head + ":" + name) != data:
            raise Refusal("source is not the exact committed file: " + name)
        if name in UNCHANGED and (hashlib.sha256(data).hexdigest() != UNCHANGED[name]
                or q.runner._git(ROOT, "show", BASE + ":" + name) != data):
            raise Refusal("frozen q/m0/AZ/model source changed")
    expected = {"source_commit": head, "driver_sha256": q.runner.sha256_file(ROOT / DRIVER),
                "pyoomph_commit": q.model.PYOOMPH_COMMIT, "native_core_sha256": CORE}
    if (environment["native_core"]["sha256"] != CORE
            or any(policy[key] != value for key, value in expected.items())):
        raise Refusal("consumer source or exact a186/core binding differs")


def settings_contract(value):
    value = exact(value, {"tol", "maxit", "ncv", "infinite_eigenvalue_cutoff"}, "bound Spectra settings")
    if (any(type(value[key]) not in (int, float) or not math.isfinite(value[key])
            or not 0 < value[key] < 1 for key in ("tol", "infinite_eigenvalue_cutoff"))
            or type(value["maxit"]) is not int or value["maxit"] <= 0
            or type(value["ncv"]) is not int or value["ncv"] < SEARCH["count"] + 2):
        raise Refusal("Spectra settings remain unbound or invalid")
    return value


def prepare(policy_record, *, component=None, environment=None):
    policy = exact(q.read_bound(policy_record), POLICY_KEYS, "current m1 policy")
    q.shared.identifier(policy["action_id"])
    q.shared.check_time(policy["not_after_utc"])
    if (policy["schema"] != SCHEMA or policy["search"] != SEARCH
            or type(policy["search"].get("mode")) is not int
            or type(policy["search"].get("count")) is not int
            or policy["backward_error_max"] != 1e-8
            or type(policy["backward_error_max"]) not in (int, float)
            or type(policy["pairing_relative_max"]) not in (int, float)
            or not math.isfinite(policy["pairing_relative_max"])
            or not 0 < policy["pairing_relative_max"] <= 1e-8):
        raise Refusal("only the same-anchor scalar m1/eight-root search with unchanged backward gate is supported")
    settings_contract(policy["solver_settings"])
    component = q.runner.component_revision(ROOT) if component is None else component
    environment = q.runner.pyoomph_revision() if environment is None else environment
    source_contract(policy, component, environment)
    case = q.model.validate_case(q.read_bound(policy["case"]))
    physics = case["physics"]
    if (any(physics.get(key) != value for key, value in {"problem": "finite_gas_bubble",
            "bond": 1.56, "domain_over_r": 15, "vhat": 3.3}.items())
            or case["mesh"]["template"] != q.TEMPLATE["class"]
            or any(case["tolerances"][key] != value for key, value in q.shared.GATES.items())):
        raise Refusal("same case or five original raw gates differ")
    # The mapped validator binds the parent's own case, including its Ca, and
    # preserves the distinct reconstruction and AZ-child evidence contracts.
    parent = anchor.parent_contract(policy["parent"], policy["case"], case)
    if any(parent["root"][key] != policy[key] for key in ("pyoomph_commit", "native_core_sha256")):
        raise Refusal("parent/consumer native build differs")
    attempt = exact(q.read_bound(policy["attempt"]),
        {"schema", "action_id", "case", "output", "runner", *q.SOURCE_KEYS}, "m1 attempt")
    if attempt != {"schema": SCHEMA + "/attempt", "action_id": policy["action_id"],
            "case": policy["case"], "output": policy["output"], "runner": str(ROOT / DRIVER),
            **{key: policy[key] for key in q.SOURCE_KEYS}}:
        raise Refusal("attempt identity differs")
    output = q.output_path(policy["output"])
    anchor.protect_custody(output, parent)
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
    admission = exact(q.read_bound(record), {"schema", "policy", "reservation", "not_after_utc"}, "m1 admission")
    reservation = exact(q.read_bound(admission["reservation"]), {"schema", "policy", "caps", "decoder_limits",
        "resources", "whole_allowance_reserved", "prior_expenditure", "historical_totals", "not_after_utc"}, "m1 reservation")
    for value, suffix in ((admission, "/admission"), (reservation, "/reservation")):
        if value["schema"] != SCHEMA + suffix or value["policy"] != d["policy_record"]:
            raise Refusal("authority does not bind this m1 consumer")
        q.shared.check_time(value["not_after_utc"])
        if datetime.fromisoformat(value["not_after_utc"]) > datetime.fromisoformat(d["policy"]["not_after_utc"]):
            raise Refusal("subordinate authority extends policy")
    q.shared.check_time(d["policy"]["not_after_utc"])
    settings_contract(d["policy"]["solver_settings"])
    caps = exact(reservation["caps"], CAPS, "finite m1 caps")
    if (reservation["whole_allowance_reserved"] is not True
            or any(type(value) is not int or value <= 0 for value in caps.values())
            or any(caps[key] != 2 for key in ("eigensolve", "factorization", "matrix_assembly"))):
        raise Refusal("two searches/two factor attempts/up to two assemblies require explicit finite authority")
    if any(caps[key] < minimum for key, minimum in LIFECYCLE_MINIMA.items()):
        raise Refusal("deterministic m1 lifecycle allowance is underfunded before whole claim")
    if caps["map_getter_calls"] < NATIVE_GETTER_MINIMUM:
        raise Refusal("necessary m1 native getter minimum is underfunded before whole claim")
    limits = exact(reservation["decoder_limits"],
        {"max_encoded_bytes", "max_decoded_bytes", "max_header_bytes"}, "finite decoder limits")
    if (any(type(value) is not int or value <= 0 for value in limits.values())
            or limits["max_header_bytes"] > limits["max_decoded_bytes"]):
        raise Refusal("decoder limits remain unbound")
    resources = exact(reservation["resources"], {"reservation_id", "host", "cpus", "memory_bytes"}, "resources")
    q.shared.identifier(resources["reservation_id"])
    if (not isinstance(resources["host"], str) or not resources["host"]
            or not isinstance(resources["cpus"], list) or not resources["cpus"]
            or any(type(cpu) is not int or cpu < 0 for cpu in resources["cpus"])
            or len(set(resources["cpus"])) != len(resources["cpus"])
            or type(resources["memory_bytes"]) is not int or resources["memory_bytes"] <= 0
            or any(not isinstance(reservation[key], dict) for key in ("prior_expenditure", "historical_totals"))):
        raise Refusal("resources or cumulative expenditure remain unbound")
    return admission, reservation


class Budget(q.Budget):
    """Permanent whole allowance claim; every call debits before entry."""
    def __init__(self, d, record, admission, reservation):
        super().__init__(d, record, admission, reservation)
        self.used = dict.fromkeys(CAPS, 0)
        self.chunk_sizes = {"map_getter_calls": 256, "map_bytes": 65536,
                            "matvec": d["policy"]["solver_settings"]["ncv"]}
        quantum = d["policy"]["solver_settings"]["ncv"]
        self.chunk_sizes.update({key: quantum * units for key, units in
            {"op_applications": 1, "linear_solves": 3, "sparse_actions": 7,
             "correction_passes": 2, "residual_evaluations": 3,
             "vector_storage_bytes": 1, "transform_values": 1,
             "nnz_values_visited": 1}.items()})
        self.available = dict.fromkeys(self.chunk_sizes, 0)
        self.local_entered = dict.fromkeys(self.chunk_sizes, 0)
        self.completed_calls = dict.fromkeys(("map_getter_calls", "matvec", "op_applications",
            "linear_solves", "sparse_actions", "correction_passes", "residual_evaluations"), 0)
        self.uncertain_calls = dict.fromkeys(self.completed_calls, 0)
        self.fixed_chunk_contracts = []
        self.deadline = min((d["policy"]["not_after_utc"], admission["not_after_utc"],
                             reservation["not_after_utc"]), key=datetime.fromisoformat)
        self.last_observation = None

    def configure_fixed_work(self, n, jnnz, mnnz, effective_ncv):
        """Bind per-role chunk rounding before any fixed-action expenditure.

        Q is the effective native ncv, never an inferred iteration minimum.
        For any key with quantum C and local total U, reserved spending is
        <= U + C - 1 (the finite cap can truncate the last chunk). No refund.
        Byte/transform/visit units are conservative work reservations, not
        measured allocations or completed calls.
        """
        if any(type(value) is not int or value < 0 for value in (n, jnnz, mnnz, effective_ncv)) or not 0 < effective_ncv <= n:
            raise Refusal("invalid fixed-action chunk dimensions")
        rates = {"matvec": 1, "op_applications": 1, "linear_solves": 3, "sparse_actions": 7,
            "correction_passes": 2, "residual_evaluations": 3,
            "vector_storage_bytes": n * (12 * fixed.P.itemsize + 8 * 16),
            "transform_values": 32 * n, "nnz_values_visited": 3 * jnnz + 4 * mnnz}
        sizes = {key: max(1, effective_ncv * units) for key, units in rates.items()}
        # Supplied adjoint pencils have the same shape/sparsity. Changing a
        # quantum with outstanding reservations would invalidate its bound.
        if self.fixed_chunk_contracts and sizes != self.fixed_chunk_contracts[-1]["chunk_sizes"]:
            raise Refusal("fixed-action chunk geometry changed between roles")
        self.chunk_sizes.update(sizes)
        self.fixed_chunk_contracts.append({"n": n, "effective_ncv": effective_ncv,
            "per_completed_OP_units": rates, "chunk_sizes": sizes,
            "maximum_unused_units_per_key": {key: size - 1 for key, size in sizes.items()},
            "native_ncv_callback_minimum": "UNPROVED; no pre-claim ncv work bound asserted"})

    def check_entry(self):
        q.shared.check_time(self.deadline)

    def claim_once(self):
        if admission_for(self.admission_record, self.d) != (self.admission, self.reservation):
            raise Refusal("authority changed before irreversible whole claim")
        self.path = Path(self.d["policy"]["attempt"]["path"]).parent / ("m1-" + self.d["policy"]["action_id"] + ".spent.json")
        q.shared.exclusive(self.path, {"schema": SCHEMA + "/spent", "policy": self.d["policy_record"],
            "admission": self.admission_record, "caps": self.reservation["caps"],
            "whole_allowance_spent": True, "refunds": False})
        self.claim_created, self.claim = True, q.record(self.path)
        self.ledger = self.path.with_suffix(".jsonl")
        fd = os.open(self.ledger, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        os.close(fd)

    def debit(self, operation, units=1):
        """Reserve chunks durably before entry; unused reserved units stay spent.

        For G getters / B map bytes / K callbacks, size caps prospectively as
        256*ceil(G/256), 65536*ceil(B/65536), ncv*ceil(K/ncv), respectively.
        These symbolic formulas bind no actual mesh, callback or byte counts.
        Local counters/deadlines are checked before every counted entry. Full
        authority hashes are checked at each durable chunk and final audit.
        The final clock check follows ledger fsync; the unavoidable gap from
        that check to entry remains. Ledger timestamps describe reservation
        preparation or observation, never actual native entry times.
        """
        if operation not in self.chunk_sizes:
            self._durable_debit(operation, units)
            q.shared.check_time(self.deadline)
            return
        if self.claim is None or type(units) is not int or units < 0:
            raise Refusal("invalid local debit before claimed allowance")
        q.shared.check_time(self.deadline)
        needed = max(0, units - self.available[operation])
        if needed:
            remaining = self.reservation["caps"][operation] - self.used[operation]
            if needed > remaining:
                raise Refusal("operation cap exhausted before local entry: " + operation)
            reservation = min(remaining, max(self.chunk_sizes[operation], needed))
            self._durable_debit(operation, reservation)
            self.available[operation] += reservation
        q.shared.check_time(self.deadline)
        self.available[operation] -= units
        self.local_entered[operation] += units

    def complete(self, operation, units=1):
        if operation in self.completed_calls:
            if (type(units) is not int or units < 0 or units > self.local_entered[operation]
                    - self.completed_calls[operation] - self.uncertain_calls[operation]):
                raise Refusal("completed call lacks a local pre-reserved entry")
            self.completed_calls[operation] += units

    def uncertain(self, operation, units=1):
        if operation in self.uncertain_calls:
            if (type(units) is not int or units < 0 or units > self.local_entered[operation]
                    - self.completed_calls[operation] - self.uncertain_calls[operation]):
                raise Refusal("uncertain call lacks a local pre-reserved entry")
            self.uncertain_calls[operation] += units

    def _append(self, event):
        fd = os.open(self.ledger, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        with os.fdopen(fd, "a") as stream:
            line = json.dumps(event, sort_keys=True) + "\n"
            if stream.write(line) != len(line):
                raise OSError("short debit ledger write")
            stream.flush()
            os.fsync(stream.fileno())
        self.events.append(event)

    def _durable_debit(self, operation, units=1):
        if self.claim is None:
            raise Refusal("entry before whole allowance claim")
        if admission_for(self.admission_record, self.d) != (self.admission, self.reservation):
            raise Refusal("finite authority changed")
        if (operation not in CAPS or type(units) is not int or units < 0
                or units > self.reservation["caps"][operation] - self.used[operation]):
            raise Refusal("operation cap exhausted or invalid before call: " + str(operation))
        self.used[operation] += units
        event = {"sequence": len(self.events), "operation": operation, "units": units,
            "used": self.used[operation], "before_call": True, "kind": "reserved_debit",
            "at": datetime.now(UTC).isoformat()}
        self._append(event)

    def audit_records(self, *, required=False):
        observation = {"locally_entered_units": self.local_entered.copy(),
            "observed_completed_calls": self.completed_calls.copy(), "uncertain_calls": self.uncertain_calls.copy(),
            "unused_reserved_units_spent": self.available.copy(),
            "fixed_action_chunks": copy.deepcopy(self.fixed_chunk_contracts),
            "unfinished_local_calls": {key: self.local_entered[key] - self.completed_calls[key]
                - self.uncertain_calls[key] for key in self.completed_calls},
            "crash_without_final_observation": "actual calls UNKNOWN; durable reservation remains spent"}
        result = {"spent_claim": copy.deepcopy(self.claim), "ledger": None, "ledger_complete": False,
            "local_accounting": observation, "authority_revalidated": False, "observation_durable": False}
        errors = []
        try:
            if admission_for(self.admission_record, self.d) != (self.admission, self.reservation):
                raise Refusal("authority changed at final audit")
            result["authority_revalidated"] = True
            if observation != self.last_observation:
                self._append({"sequence": len(self.events), "kind": "local_observation",
                              "at": datetime.now(UTC).isoformat(), **observation})
                self.last_observation = copy.deepcopy(observation)
            q.shared.check_time(self.deadline)
            result["observation_durable"] = True
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            errors.append(repr(error))
        # Recover each artifact independently, even if authority expired or
        # changed. These records and local counters grant no qualification.
        for key, attribute in (("spent_claim", "path"), ("ledger", "ledger")):
            try:
                result[key] = q.record(getattr(self, attribute))
            except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
                errors.append(repr(error))
        try:
            rows = [json.loads(line) for line in self.ledger.read_text().splitlines()]
            totals = dict.fromkeys(CAPS, 0)
            for row in rows:
                if row.get("kind", "reserved_debit") == "reserved_debit":
                    totals[row["operation"]] += row["units"]
            result["ledger_complete"] = (result["authority_revalidated"] and result["observation_durable"]
                and not errors and rows == self.events and totals == self.used and result["spent_claim"] == self.claim)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            errors.append(repr(error))
        if errors:
            result["audit_error"] = "; ".join(errors)
        if required and not result["ledger_complete"]:
            raise Refusal("complete exact spent/ledger audit unavailable")
        return result


def budget_call(budget, operation, function, *args, **kwargs):
    """Keep completed and uncertain calls separate from pre-reserved spending."""
    budget.debit(operation)
    try:
        value = function(*args, **kwargs)
    except BaseException:
        if hasattr(budget, "uncertain"):
            budget.uncertain(operation)
        raise
    if hasattr(budget, "complete"):
        budget.complete(operation)
    return value


@contextmanager
def finite_guards(problem_type, bulk_types, ode_type, meshstate, backend):
    """Own m1 guard: producer and m0 guards remain byte-identical."""
    denied = []

    def deny(name):
        def call(*args, **kwargs):
            denied.append(name)
            raise Refusal("forbidden current m1 operation: " + name)
        return call

    eigen = {"solve_eigenproblem": "eigensolve", "actions_before_eigen_solve": "eigen_prepare",
             "assemble_eigenproblem_matrices": "matrix_assembly",
             "setup_forced_zero_dof_list_for_eigenproblems": "eigen_prepare"}
    with ExitStack() as stack:
        for name in q.FORBIDDEN:
            if hasattr(problem_type, name) and name not in eigen:
                stack.enter_context(q.patched(problem_type, name, deny(name)))
        for name, operation in {**eigen, "initialise": "initialise", "load_state": "load_state",
                "save_state": "save_state", "_snapshot_state": "snapshot", "get_residuals": "get_residuals",
                "setup_pinning": "bc_calls", "reapply_boundary_conditions": "bc_calls"}.items():
            original = getattr(problem_type, name)

            def call(problem, *args, _name=name, _op=operation, _original=original, **kwargs):
                if _name in eigen and backend.mode != "right":
                    return deny(_name)(problem)
                if _name == "solve_eigenproblem" and (args != (8,) or kwargs != {
                        "shift": 0.001, "azimuthal_m": 1, "quiet": True, "sort": False}):
                    return deny("alternate-right-search")(problem)
                if _name == "assemble_eigenproblem_matrices" and (args != (0,) or kwargs
                        or problem._azimuthal_mode_param_m.value != 1
                        or problem._get_solved_residual() not in CONTRIBUTIONS):
                    return deny("alternate-assembly")(problem)
                backend.budget.debit(_op)
                try:
                    result = _original(problem, *args, **kwargs)
                except BaseException:
                    if _name == "assemble_eigenproblem_matrices":
                        backend.assembly_failed = True
                    raise
                if _name == "setup_forced_zero_dof_list_for_eigenproblems":
                    if any(not isinstance(value, str) or not value for value in result):
                        raise Refusal("stock recursive selectors contain a non-field origin")
                    backend.forced_zero_selectors = sorted(result)
                return result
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
            raise Refusal("a forbidden entry was attempted and swallowed")


@contextmanager
def refuse_additional_constraints(node_type, backend):
    """Exclude C1 reductions whose master map a186 does not expose to Python.

    a186 nodes.cpp46 and nanobind/mesh.cpp481-487 provide the addition route;
    generic.py1626 and ALE.py875 use it. Install before constructing any mesh.
    Clearing constraints during ordinary BC reapplication remains supported.
    """
    attempted = []
    backend.additional_constraints_guarded = False

    def refuse(node, *args, **kwargs):
        attempted.append((args, kwargs))
        backend.additional_constraints_guarded = False
        raise Refusal("additional C1 constraints have no admitted native master map")

    with q.patched(node_type, "set_additional_dof_constraint", refuse):
        backend.additional_constraints_guarded = True
        try:
            yield
            if attempted:
                raise Refusal("an additional C1 constraint attempt was swallowed")
        finally:
            backend.additional_constraints_guarded = False


def audit_forced_rows(solver, selectors, stock_type, budget, *, applied=False):
    if (solver.real_contribution, solver.imag_contribution) != CONTRIBUTIONS:
        raise Refusal("m1 expansion contribution names differ")
    if (not isinstance(selectors, list) or len(selectors) != len(set(selectors))
            or any(not isinstance(value, str) or not value for value in selectors)
            or not {"globals/U", "gas_volume/pressure"}.issubset(selectors)):
        raise Refusal("complete recursive m1 selectors including both globals are required")
    manipulators = solver.matrix_manipulators
    if (len(manipulators) != 1 or type(manipulators[0]) is not stock_type
            or manipulators[0].problem is not solver.problem
            or manipulators[0].doflist != set(selectors)):
        raise Refusal("unexpected stock right row manipulator or selectors")
    manipulator, origins, union = manipulators[0], [], set()
    for selector in selectors:
        rows = budget_call(budget, "map_getter_calls", manipulator.resolve_equations_by_name, selector)
        if not isinstance(rows, set) or any(type(row) is not int or row < 0 for row in rows):
            raise Refusal("invalid native selector equation resolution")
        origins.append({"selector": selector, "mesh_path": selector.rsplit("/", 1)[0],
                        "field": selector.rsplit("/", 1)[1], "equations": sorted(rows)})
        union.update(rows)
    if budget_call(budget, "map_getter_calls", manipulator._resolve_zeromap) != union or (applied and manipulator.zeromap != union):
        raise Refusal("complete recursive selector union differs from applied rows")
    return {"origins": origins, "resolved_equation_indices": sorted(union),
        "pinned_negative_equations": "omitted by the stock resolver; retained explicitly in interface incidence"}


def check_forced_pencil(A, M, rows):
    import numpy as np
    for row in rows:
        if not 0 <= row < A.shape[0]:
            raise Refusal("forced row outside current m1 basis")
        a, m = A.getrow(row), M.getrow(row)
        keep = a.data != 0
        if (not np.array_equal(a.indices[keep], [row]) or not np.array_equal(a.data[keep], [1])
                or np.any(m.data != 0)):
            raise Refusal("right constraint must be an identity A row and zero M row")


def assemble_complex(solver, outer):
    """Copy each borrowed block before another native assembly can invalidate it.

    a186 generic.py1184-1227 supplies the sign, expansion and stock row rule.
    This adapter also retains the separate expansion blocks actually consumed.
    """
    import numpy as np
    from scipy.sparse import csr_matrix

    problem, budget = solver.problem, outer.budget
    if outer.capture is not None or problem._azimuthal_mode_param_m.value != 1:
        raise Refusal("second pencil capture or non-m1 preparation")
    before = audit_forced_rows(solver, outer.forced_zero_selectors, outer.stock_zero_type, budget)

    def block():
        raw = problem.assemble_eigenproblem_matrices(0)
        if len(raw) != 11:
            raise Refusal("a186 assembly return shape differs")
        n, mn, mr, mv, mc, mp, jn, jr, jv, jc, jp = raw
        if n != problem.ndof() or mr != n or jr != n or n <= SEARCH["count"] + 2:
            raise Refusal("distributed, small or inconsistent current eigenbasis")
        budget.debit("matrix_values", 2 * (int(mn) + int(jn)) + len(mp) + len(jp))
        # copy=True covers data, indices and indptr, before the imaginary entry.
        M = csr_matrix((mv, mc, mp), shape=(n, n), copy=True)
        A = csr_matrix((-np.asarray(jv), jc, jp), shape=(n, n), copy=True)
        if M.nnz != mn or A.nnz != jn or not np.isfinite(A.data).all() or not np.isfinite(M.data).all():
            raise Refusal("nonfinite or inconsistent native expansion block")
        return A, M

    primary = None
    try:
        if not problem._set_solved_residual(CONTRIBUTIONS[0], True, False):
            raise Refusal("real m1 contribution is unavailable")
        real_A, real_M = block()
        has_imaginary = problem._set_solved_residual(CONTRIBUTIONS[1], False, False)
        if has_imaginary:
            imag_A, imag_M = block()
        else:
            imag_A, imag_M = csr_matrix(real_A.shape), csr_matrix(real_M.shape)
        if real_A.shape != imag_A.shape or real_M.shape != imag_M.shape:
            raise Refusal("real/imaginary basis dimensions differ")
        budget.debit("matrix_values", 4 * (real_A.nnz + real_M.nnz + imag_A.nnz + imag_M.nnz)
                     + 4 * (len(real_A.indptr) + len(real_M.indptr)))
        A, M = (real_A + 1j * imag_A).tocsr(), (real_M + 1j * imag_M).tocsr()
        for manipulator in solver.matrix_manipulators:
            A, M = manipulator.apply_on_J_and_M(solver, A, M)
        after = audit_forced_rows(solver, outer.forced_zero_selectors, outer.stock_zero_type, budget, applied=True)
        if before != after:
            raise Refusal("forced selector resolution changed during assembly")
        check_forced_pencil(A, M, after["resolved_equation_indices"])
        outer.capture = (A.copy(), M.copy())
        outer.blocks = {"real_A": real_A, "real_M": real_M, "imag_A": imag_A, "imag_M": imag_M}
        outer.selector_audit, outer.imaginary_registered = after, bool(has_imaginary)
        outer.bank.update(A=outer.capture[0], M=outer.capture[1], blocks=outer.blocks,
                          forced_zero_selector_audit=after)
        return A, M, A.shape[0], True
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            problem._set_solved_residual("", True, True)
        except BaseException as error:
            if primary is None:
                raise
            primary.add_note("expansion residual restoration failed: " + repr(error))


def configure_solver(solver, settings):
    for name, value in settings_contract(settings).items():
        setattr(solver, name, value)
    solver.max_retries, solver.use_pardiso, solver.exploit_proven_symmetry = 0, False, False


def sparse_fingerprint(matrix):
    return {"shape": list(matrix.shape), "dtype": str(matrix.dtype),
            **{name: hashlib.sha256(getattr(matrix, name).tobytes()).hexdigest()
               for name in ("data", "indices", "indptr")}}


def solver_types(base_type, outer):
    """Separate adapters; the adjoint custom branch cannot assemble or row-mask."""
    def counted_operator(solver, base_make, *args, **kwargs):
        outer.budget.debit("factorization")
        operator, complex_ = base_make(*args, **kwargs)

        class CountedOperator:
            def matvec(self, vector):
                return budget_call(outer.budget, "matvec", operator.matvec, vector)

            __call__ = matvec

            def __getattr__(self, name):
                return getattr(operator, name)
        return CountedOperator(), complex_

    class FixedTwoPass:
        def _solve_dense(self, *args, **kwargs):
            raise Refusal("fixed two-pass requires native Arnoldi; dense fallback forbidden")

        def _solve_arnoldi(self, *args, **kwargs):
            return fixed.solve_arnoldi(self, outer, self.fixed_role, *args, **kwargs, counted_call=budget_call)

    class RightSolver(FixedTwoPass, base_type):
        fixed_role = "right"
        def get_J_M_n_and_type(self):
            return assemble_complex(self, outer)

        def _make_operator(self, *args, **kwargs):
            return counted_operator(self, super()._make_operator, *args, **kwargs)

        def solve(self, neval, *args, **kwargs):
            if neval != 8 or kwargs.get("custom_J_and_M") is not None or kwargs.get("with_left_eigenvectors", False):
                raise Refusal("alternate right search")
            values, vectors, A, M = super().solve(neval, *args, **kwargs)
            outer.retain_bank("right", values, vectors)
            if outer.capture is None or (A != outer.capture[0]).nnz or (M != outer.capture[1]).nnz:
                raise Refusal("right solver returned a different consumed pencil")
            outer.capture_basis(self.problem)
            return values, vectors, A, M

    class AdjointSolver(FixedTwoPass, base_type):
        fixed_role = "left"
        def get_J_M_n_and_type(self):
            raise Refusal("custom adjoint must not get_J_M or assemble FEM")

        def _make_operator(self, *args, **kwargs):
            return counted_operator(self, super()._make_operator, *args, **kwargs)

        def solve(self, neval, *args, **kwargs):
            import numpy as np
            if (self is self.problem.get_eigen_solver() or self.matrix_manipulators or args or neval != 8
                    or set(kwargs) != {"shift", "sort", "quiet", "custom_J_and_M", "with_left_eigenvectors"}
                    or kwargs["with_left_eigenvectors"] is not False or kwargs["sort"] is not False
                    or kwargs["quiet"] is not True or kwargs["shift"] != complex(SEARCH["shift"]).conjugate()):
                raise Refusal("dedicated custom adjoint controls differ")
            custom = kwargs["custom_J_and_M"]
            if not isinstance(custom, tuple) or len(custom) != 2:
                raise Refusal("adjoint must consume the copied complex Hermitian pencil")
            fingerprints = tuple(sparse_fingerprint(matrix) for matrix in custom)
            for actual, original in zip(fingerprints, outer.capture, strict=True):
                expected = original.conj().T.tocsr()
                if actual != sparse_fingerprint(expected):
                    raise Refusal("adjoint must consume the copied complex Hermitian pencil")
                del expected  # No second transpose remains live during factorisation.
            outer.budget.debit("eigensolve")
            values, vectors, A, M = super().solve(neval, **kwargs)
            outer.retain_bank("left", values, vectors)
            if (self.matrix_manipulators or tuple(sparse_fingerprint(matrix) for matrix in (A, M)) != fingerprints
                    or tuple(sparse_fingerprint(matrix) for matrix in custom) != fingerprints):
                raise Refusal("custom adjoint modified its matrices or row manipulators")
            if not np.isfinite(A.data).all() or not np.isfinite(M.data).all():
                raise Refusal("custom adjoint pencil became nonfinite")
            return values, vectors, A, M
    return RightSolver, AdjointSolver


def match_roots(right, left, tolerance):
    matches = root_pairing(right, left, tolerance)
    if any(item["status"] != "unique" for item in matches) or len(matches) != len(left):
        raise Refusal("missing or ambiguous conjugate-eigenvalue pairing")
    return [item["left_index"] for item in matches]


def root_pairing(right, left, tolerance):
    """Only mutually unique graph edges are matches; no tie is assigned."""
    import numpy as np
    right, left = np.asarray(right), np.asarray(left)
    if (right.ndim != 1 or left.ndim != 1 or not len(right)
            or not np.isfinite(right).all() or not np.isfinite(left).all()):
        raise Refusal("missing or nonfinite right/adjoint bank")
    distances = abs(right.conjugate()[:, None] - left[None, :])
    scales = np.maximum(1., np.maximum(abs(right[:, None]), abs(left[None, :])))
    matches = distances <= tolerance * scales
    result = []
    for row in matches:
        candidates = np.flatnonzero(row).astype(int).tolist()
        unique = len(candidates) == 1 and int(matches[:, candidates[0]].sum()) == 1
        result.append({"status": "unique" if unique else "missing" if not candidates else "ambiguous",
                       "left_index": candidates[0] if unique else None, "candidate_left_indices": candidates})
    return result


def inspect_pairs(bank, tolerance=1e-8, pairing_tolerance=1e-8, *, budget=None, own_left=True):
    """Original complex right/adjoint residuals and scaling-dependent proxies."""
    import numpy as np
    from scipy.sparse.linalg import norm
    A, M = bank["A"], bank["M"]
    n = A.shape[0]
    values, vectors = np.asarray(bank["right_values"]), np.asarray(bank["right_vectors"])
    left_values = np.asarray(bank.get("left_values", np.empty(0, dtype=complex)))
    left_vectors = np.asarray(bank.get("left_vectors", np.empty((0, n), dtype=complex)))
    if (A.shape != (n, n) or M.shape != A.shape or n <= 0 or not M.nnz
            or not np.isfinite(A.data).all() or not np.isfinite(M.data).all()
            or np.asarray(vectors).shape != (len(values), n)
            or np.asarray(left_vectors).shape != (len(left_values), n)
            or len(values) > SEARCH["count"] or len(left_values) > SEARCH["count"] or tolerance != 1e-8):
        raise Refusal("complex pencil, vector dimensions or original backward contract differs")
    pairing = root_pairing(values, left_values, pairing_tolerance)
    forced = bank["forced_zero_selector_audit"]["resolved_equation_indices"]
    check_forced_pencil(A, M, forced)
    norms = (float(norm(A, 1)), float(norm(M, 1)), float(norm(A.conj().T, 1)), float(norm(M.conj().T, 1)))
    if not np.isfinite(norms).all():
        raise Refusal("pencil norm overflow")
    roots = []
    own_left_error = None
    for index, match in enumerate(pairing):
        j = match["left_index"]
        value, v = values[index], vectors[index]
        w = None if j is None else left_vectors[j]
        reasons = []
        diagnostics = {}
        roles = [("right", v, A, M, value, *norms[:2])]
        if j is None:
            reasons.append(match["status"] + " conjugate-eigenvalue pairing")
        else:
            roles.append(("adjoint", w, A.conj().T, M.conj().T, value.conjugate(), *norms[2:]))
            roles.append(("adjoint_own", w, roles[-1][2], roles[-1][3], left_values[j], *norms[2:]))
        for role, vector, X, Y, root, anorm, mnorm in roles:
            if role == "adjoint_own":
                if own_left and own_left_error is None and budget is not None:
                    try:
                        budget.debit("auxiliary_checks")
                        budget.debit("vector_storage_bytes", int(n * 8 * 16))
                        budget.debit("transform_values", int(n * 16))
                        budget.debit("auxiliary_matvecs", 2)
                        budget.debit("nnz_values_visited", int(X.nnz + Y.nnz))
                    except Exception as error:
                        own_left_error = repr(error)
                if not own_left or own_left_error is not None:
                    diagnostics[role] = {"status": "refused" if own_left_error else "unavailable",
                        "error": own_left_error, "backward_error": None,
                        "action_relative_residual": None, "mass_action_l2": None}
                    reasons.append("adjoint_own gate unavailable/refused")
                    continue
            vector_norm = float(np.linalg.norm(vector))
            if not np.isfinite(vector).all() or not math.isfinite(vector_norm) or vector_norm == 0:
                reasons.append("nonfinite or zero returned " + role + " vector")
                diagnostics[role] = {"backward_error": None, "action_relative_residual": None, "mass_action_l2": None}
                continue
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                if role == "adjoint_own" and budget is not None and hasattr(budget, "check_entry"):
                    try:
                        budget.check_entry()
                    except Exception as error:
                        own_left_error = repr(error)
                        diagnostics[role] = {"status": "refused", "error": own_left_error,
                            "backward_error": None, "action_relative_residual": None, "mass_action_l2": None}
                        reasons.append("adjoint_own gate unavailable/refused")
                        continue
                mass, action = Y @ vector, X @ vector
                mass_norm, residual = float(np.linalg.norm(mass)), float(np.linalg.norm(action - root * mass))
                denominator = (anorm + abs(root) * mnorm) * vector_norm
                eta = residual / denominator if denominator else math.inf
                action_denominator = np.linalg.norm(action) + abs(root) * mass_norm
                action_relative = residual / action_denominator if action_denominator else math.inf
            if mass_norm == 0 or not math.isfinite(mass_norm):
                reasons.append(role + " zero/nonfinite corresponding mass action")
            if not math.isfinite(eta) or eta > tolerance:
                reasons.append(role + " original-pencil backward residual exceeds 1e-8")
            diagnostics[role] = {"backward_error": q.diagnostic_value(eta),
                "action_relative_residual": q.diagnostic_value(float(action_relative)),
                "mass_action_l2": q.diagnostic_value(mass_norm)}
        if forced and np.any(abs(v[forced]) > tolerance * np.linalg.norm(v)):
            reasons.append("right forced coefficients are nonzero")
        # Right forced rows become columns in A^H. No zero condition is imposed
        # on w[forced], which can be nonzero for an entirely valid left vector.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            pairing_value = None if w is None else complex(np.vdot(w, M @ v))
            proxy = float(np.linalg.norm(v) * np.linalg.norm(w) / abs(pairing_value)) if pairing_value else math.inf
        if j is not None and (not pairing_value or not np.isfinite(pairing_value) or not math.isfinite(proxy)):
            reasons.append("zero/nonfinite w^H M v pairing")
        roots.append({"right_index": index, "left_index": j, "real": float(value.real), "imag": float(value.imag),
            "angular_frequency_code": float(value.imag), "pairing_status": match["status"],
            "candidate_left_indices": match["candidate_left_indices"],
            "adjoint_root_real": None if j is None else float(left_values[j].real),
            "adjoint_root_imag": None if j is None else float(left_values[j].imag), **diagnostics,
            "w_H_M_v": None if pairing_value is None else q.diagnostic_value({"real": pairing_value.real, "imag": pairing_value.imag}),
            "original_pencil_pair_condition_proxy": q.diagnostic_value(proxy),
            "proxy_interpretation": "scaling-dependent first-order simple-pair proxy; no forward bound",
            "accepted_current_pair": not reasons, "rejection_reasons": reasons})
    unique = sum(item["status"] == "unique" for item in pairing)
    return {"n": n, "A_nnz": A.nnz, "M_nnz": M.nnz, "roots": roots, "pairing": pairing,
        "right_returned_count": len(values), "left_returned_count": len(left_values) if "left_values" in bank else None,
        "left_bank_status": "returned" if "left_values" in bank else "UNAVAILABLE",
        "own_left_work_error": own_left_error,
        "uniquely_matched_count": unique, "accepted_pair_count": sum(root["accepted_current_pair"] for root in roots),
        "unmatched_left_indices": sorted(set(range(len(left_values))) - {item["left_index"] for item in pairing if item["left_index"] is not None}),
        "returned_count": len(values), "requested_count": 8, "raw_J_convention": "dR/du",
        "eigen_A_convention": "A=-raw_J", "adjoint_convention": "A^H w=conj(lambda) M^H w", **NONCLAIMS}


def capture_interface_map(problem, budget, *, additional_constraints_guarded=False):
    """Native topology and incidence in the live m1 basis, without coordinate joins.

    Only liquid/interface, gas/interface and their recursive children are
    covered. Node identities are held native wrappers and structural element
    incidences; equal coordinates do not identify nodes. Hanging constraints
    use a186 masters/weights, with index=-1 only for positions.

    For this two-coordinate map, the counted getter formula is
    G=6+sum_meshes(4+nelement)+sum_elements(1+15*nnode+sum_nodes(1+nvalue)
    +sum_noncoordinate_fields(1+5*ncarrying))+5*H, where H counts all
    recursively visited master edges, including repeated alias incidences.
    Stock row audits add two resolver passes, 2*(nselectors+1), separately.
    This is a sizing formula, not a measured current-case count.
    """
    import numpy as np
    if not additional_constraints_guarded:
        raise Refusal("interface mapping requires additional C1 constraints excluded since construction")
    if problem._azimuthal_mode_param_m.value != 1:
        raise Refusal("interface map must be captured in the live prepared m1 basis")

    def get(obj, name, *args):
        return budget_call(budget, "map_getter_calls", getattr(obj, name), *args)

    current_ndof = get(problem, "ndof")
    meshes, nodes, held, node_ids, visiting = [], [], [], {}, set()

    def node_id(node):
        identity = id(node)
        if identity not in node_ids:
            budget.debit("map_bytes", 256)
            node_ids[identity] = len(nodes)
            held.append(node)  # Keep wrappers alive throughout all alias resolution.
            nodes.append({"id": node_ids[identity], "incidences": [], "coordinates": None})
        return node_ids[identity]

    def walk(path, mesh):
        if id(mesh) in visiting:
            raise Refusal("cyclic interface mesh registry")
        visiting.add(id(mesh))
        elements = [get(mesh, "element_pt", index) for index in range(get(mesh, "nelement"))]
        keys = np.asarray(get(mesh, "get_interface_element_structural_keys"), dtype=np.int64)
        if keys.size != 3 * len(elements):
            raise Refusal("interface structural key count differs")
        keys = keys.reshape(-1, 3)
        if len({tuple(key) for key in keys.tolist()}) != len(elements):
            raise Refusal("duplicate structural element key in one mesh path")
        fields = get(mesh, "get_field_information")
        if not isinstance(fields, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in fields.items()):
            raise Refusal("interface field schema differs")
        entry = {"path": path, "native_full_name": get(mesh, "get_full_name"),
                 "fields": fields, "elements": []}
        budget.debit("map_bytes", len(path.encode()) + 256)
        meshes.append(entry)
        for key, element in zip(keys.tolist(), elements, strict=True):
            count = get(element, "nnode")
            if count not in (1, 3) or (path in {"liquid/interface", "gas/interface"} and count != 3):
                raise Refusal("current interface map requires P2 line elements and point intersections")
            element_nodes = [get(element, "node_pt", i) for i in range(count)]
            ids = [node_id(node) for node in element_nodes]
            local_coordinates = [list(get(element, "local_coordinate_of_node", i)) for i in range(count)]
            if (count == 3 and (any(len(value) != 1 for value in local_coordinates)
                    or not np.isfinite(local_coordinates).all()
                    or sorted(value[0] for value in local_coordinates) not in ([-1., 0., 1.], [0., 0.5, 1.]))):
                raise Refusal("P2 reference-node coordinates are unsupported or ambiguous")
            budget.debit("map_bytes", 256 + 64 * count)
            e = {"structural_key": key, "connectivity_native_order": ids, "positions": [], "fields": {},
                 "geometry_kind": "P2_line" if count == 3 else "point", "opposite_phase_nodes": [],
                 "local_coordinates": local_coordinates}
            entry["elements"].append(e)
            for local, node in enumerate(element_nodes):
                record = nodes[ids[local]]
                coordinates = [float(get(node, "x", i)) for i in range(get(node, "ndim"))]
                if len(coordinates) != 2 or not np.isfinite(coordinates).all():
                    raise Refusal("nonfinite or non-meridional interface geometry")
                if record["coordinates"] is not None and record["coordinates"] != coordinates:
                    raise Refusal("same native node changed coordinates during map capture")
                record["coordinates"] = coordinates
                record["incidences"].append({"path": path, "element": key, "local_node": local})
                opposite = get(element, "opposite_node_pt", local)
                e["opposite_phase_nodes"].append(None if opposite is None else node_id(opposite))
                data = get(node, "variable_position_pt")
                e["positions"].append([slot(node, data, coordinate, -1, element, None, set()) for coordinate in (0, 1)])
            any_hanging = any(position["hanging"] for pair in e["positions"] for position in pair)
            for node in element_nodes:
                count_values = get(node, "nvalue")
                if type(count_values) is not int or count_values < 0:
                    raise Refusal("invalid native nodal storage count")
                value_hangs = [i for i in range(count_values) if get(node, "is_hanging", i)]
                any_hanging = any_hanging or bool(value_hangs)
            for field in fields:
                if field in {"mesh_x", "mesh_y"}:
                    e["fields"][field] = {"storage": "positions", "coordinate": {"mesh_x": 0, "mesh_y": 1}[field]}
                    continue
                # Non-C2 assembly uses a space-specific hangindex at a186.
                # Per-value masters alone do not establish that expansion.
                if fields[field].rsplit("/", 1)[-1] != "C2" and any_hanging:
                    raise Refusal("non-C2 field on hanging storage needs a space-specific master map")
                data_list = list(get(element, "get_field_data_list", field, True))
                if len(data_list) != count:
                    raise Refusal("non-nodal or incomplete interface field incidence is unsupported")
                records = []
                for local, (data, index) in enumerate(data_list):
                    budget.debit("map_bytes", 192)
                    if data is None or index < 0:
                        if data is not None or index != -1:
                            raise Refusal("unresolved additional interface field storage")
                        records.append({"local_storage": local, "status": "field_absent_at_this_elemental_slot"})
                        continue
                    matches = [i for i, node in enumerate(element_nodes) if data is node]
                    if len(matches) != 1:
                        raise Refusal("non-nodal/additional interface field storage requires a separately supported map")
                    node = element_nodes[matches[0]]
                    if get(element, "get_nodal_index_by_name", node, field) != index:
                        raise Refusal("native field incidence getters disagree")
                    records.append({"local_storage": local, "node": ids[matches[0]],
                                    **slot(node, data, index, index, element, field, set())})
                e["fields"][field] = records
        # Preserve every registry path, including aliases to the same mesh.
        for name, child in getattr(mesh, "_interfacemeshes", {}).items():
            walk(path + "/" + name, child)
        visiting.remove(id(mesh))

    def slot(node, data, index, hang_index, element, field, chain):
        identity = (id(node), index, hang_index)
        if identity in chain:
            raise Refusal("cyclic hanging constraint")
        eq = int(get(data, "eqn_number", index))
        pinned = bool(get(node, "position_is_pinned", index) if field is None else get(data, "is_pinned", index))
        hanging = bool(get(node, "is_hanging", hang_index))
        masters = list(get(node, "get_hanging_masters", hang_index))
        budget.debit("map_bytes", 192)
        result = {"equation": eq, "pinned": pinned, "hanging": hanging,
                  "coordinate" if field is None else "value_index": index, "masters": []}
        if hanging:
            if (pinned or eq >= 0 or not masters
                    or not math.isclose(sum(weight for _, weight in masters), 1., rel_tol=0, abs_tol=1e-12)):
                raise Refusal("unresolved or inconsistent native hanging weights")
            for master, weight in masters:
                if not math.isfinite(weight):
                    raise Refusal("nonfinite hanging weight")
                master_index = index if field is None else get(element, "get_nodal_index_by_name", master, field)
                if master_index < 0:
                    raise Refusal("unresolved additional master field index")
                master_data = get(master, "variable_position_pt") if field is None else master
                result["masters"].append({"node": node_id(master), "weight": float(weight),
                    "slot": slot(master, master_data, master_index, -1 if field is None else master_index,
                                 element, field, chain | {identity})})
        elif masters or (eq < 0 and not pinned) or (eq >= 0 and pinned):
            raise Refusal("negative equation has an unresolved additional constraint")
        elif not pinned and not 0 <= eq < current_ndof:
            raise Refusal("interface equation outside current m1 basis")
        return result

    for root in ("liquid", "gas"):
        mesh = get(problem, "get_mesh", root)
        if get(mesh, "has_periodic_nodes"):
            raise Refusal("periodic node constraints require a separate supported incidence map")
        interface = getattr(mesh, "_interfacemeshes", {}).get("interface")
        if interface is None:
            raise Refusal("both current phase interface meshes are required")
        walk(root + "/interface", interface)
    if not nodes:
        raise Refusal("empty current interface map")
    if any(record["coordinates"] is None or not record["incidences"] for record in nodes):
        raise Refusal("hanging master lacks a proven structural interface incidence")
    if get(problem, "ndof") != current_ndof:
        raise Refusal("interface map getters changed the prepared equation count")
    result = {"schema": SCHEMA + "/interface-map", "mode": 1, "ndof": current_ndof,
        "identity": "native node object plus structural element/local-node incidences; no coordinate join",
        "geometry_order": "native unrounded connectivity; no sorting or linearisation",
        "scope": "both phase interface meshes and recursive intersections/aliases; no bulk physical-node map",
        "additional_C1_constraints": "refused by a guarded setter from before fresh Problem construction",
        "periodic_nodes": "refused", "coordinate_names": ["r", "z"], "meshes": meshes, "nodes": nodes,
        "m0_map": "MISSING; separately bound role required"}
    size = len(json.dumps(result, allow_nan=False, separators=(",", ":")).encode())
    budget.debit("map_bytes", size)
    return result


class NativeBackend(q.NativeBackend):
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

        fixed.verify_hook(SpectraEigenSolver)

        from runners.extract_paper_port import _clear_completed_failure_frames, preserving_context

        if get_mpi_nproc() not in (0, 1):
            raise Refusal("current m1 requires one serial process")
        self.budget, self.coverage, self.mode = budget, q.Coverage(budget, meshstate), "construct"
        self.capture, self.blocks, self.bank = None, {}, {}
        self.forced_zero_selectors, self.assembly_failed = None, False
        self.stock_zero_type = EigenMatrixSetDofsToZero
        right_type, self.adjoint_type = solver_types(SpectraEigenSolver, self)
        self.settings = d["policy"]["solver_settings"]
        problem_type = q.model._native_problem_types()[0]
        with refuse_additional_constraints(meshes.Node, self), finite_guards(problem_type, (meshes.MeshFromTemplate1d, meshes.MeshFromTemplate2d,
                           meshes.MeshFromTemplate3d), meshes.ODEStorageMesh, meshstate, self):
            problem = q.model.build_problem(d["case"], initial_bond=d["case"]["physics"]["bond"])
            with preserving_context(problem):
                try:
                    problem.set_output_directory(str(output))
                    problem.set_linear_solver("superlu")
                    problem.set_c_compiler("system")
                    problem.initial_adaption_steps, problem.project_initial_conditions = 0, False
                    problem.setup_for_stability_analysis(azimuthal_stability=True, analytic_hessian=False)
                    solver = right_type(problem)
                    configure_solver(solver, self.settings)
                    problem.set_eigensolver(solver)
                    problem.initialise()
                    if problem.is_distributed() or problem.get_custom_assembler() is not None:
                        raise Refusal("distributed/custom assembly is unsupported")
                    yield problem
                except BaseException as error:
                    _clear_completed_failure_frames(error)
                    raise

    def retain_bank(self, role, values, vectors):
        import numpy as np
        if role + "_values" in self.bank:
            raise Refusal("automatic retry or replacement bank is forbidden")
        self.budget.debit("eigenvector_values", int(np.asarray(values).size + np.asarray(vectors).size))
        self.bank[role + "_values"] = np.asarray(values).copy()
        self.bank[role + "_vectors"] = np.asarray(vectors).copy()

    def capture_basis(self, problem):
        import numpy as np
        before = self.prepared_signature(problem)
        types, names = problem.get_dof_description()
        self.budget.debit("storage_values", np.asarray(types).size)
        types = np.asarray(types).copy()
        self.bank.update(types=types, names=list(names))
        if (types.shape != (problem.ndof(),) or types.dtype.kind not in "iu" or not names
                or len(set(names)) != len(names) or np.any(types < 0) or np.any(types >= len(names))):
            raise Refusal("current m1 basis labels differ")
        origins = {entry["selector"]: entry["equations"] for entry in self.selector_audit["origins"]}
        for field in ("globals/U", "gas_volume/pressure"):
            rows = origins[field]
            if len(rows) != 1 or names[int(types[rows[0]])] != field:
                raise Refusal("forced global is missing or mislabelled in the actual m1 basis")
        for field in ("gas/pressure", "liquid/pressure"):
            slots = np.flatnonzero(types == list(names).index(field)) if field in names else []
            if not len(slots) or set(slots).intersection(self.selector_audit["resolved_equation_indices"]):
                raise Refusal("bulk pressure must remain active in the current m1 basis")
        self.bank.update({"A": self.capture[0], "M": self.capture[1], "types": types, "names": list(names),
            "forced_zero_selector_audit": self.selector_audit, "blocks": self.blocks})
        self.bank["interface_map"] = capture_interface_map(problem, self.budget,
            additional_constraints_guarded=self.additional_constraints_guarded)
        if self.prepared_signature(problem) != before:
            raise Refusal("same-basis map getters changed the native state")
        self.bank["map_getters_preserved_full_signature"] = True

    def search(self, problem):
        self.mode = "right"
        try:
            problem.solve_eigenproblem(8, shift=0.001, azimuthal_m=1, quiet=True, sort=False)
            if self.capture is None or "interface_map" not in self.bank:
                raise Refusal("right solve did not capture its live m1 pencil and incidence")
            self.mode = "adjoint"
            before = self.prepared_signature(problem)
            solver = self.adjoint_type(problem)
            if solver.matrix_manipulators:
                raise Refusal("fresh dedicated adjoint has unexpected matrix manipulators")
            configure_solver(solver, self.settings)
            custom = tuple(matrix.conj().T.tocsr() for matrix in self.capture)
            self.budget.debit("matrix_values", sum(2 * matrix.nnz + len(matrix.indptr) for matrix in custom))
            solver.solve(8, shift=complex(SEARCH["shift"]).conjugate(), sort=False, quiet=True,
                         custom_J_and_M=custom, with_left_eigenvectors=False)
            if self.prepared_signature(problem) != before:
                raise Refusal("custom adjoint changed the prepared physical state or caches")
            self.bank["imaginary_contribution_registered"] = self.imaginary_registered
            return self.bank
        finally:
            self.mode = "observe"

    def prepared_signature(self, problem):
        """Preservation check without the stationary helper's fixed-m0 guard."""
        import numpy as np
        self.budget.debit("signature_calls")
        self.budget.debit("coverage_calls")
        types, names = problem.get_dof_description()
        dofs, positions = problem.get_current_dofs()
        arrays = {"free": dofs, "positions": positions, "types": types,
                  "pinned": problem.get_current_pinned_values(True)}
        self.budget.debit("storage_values", sum(np.asarray(value).size for value in arrays.values()))
        setting = problem.eigen_data_in_states
        try:
            problem.eigen_data_in_states = True
            serialized = problem._snapshot_state()
        finally:
            problem.eigen_data_in_states = setting
        return {"arrays": {name: anchor.array_fingerprint(value) for name, value in arrays.items()},
            "native_snapshot_sha256": hashlib.sha256(serialized).hexdigest(), "names": list(names),
            "ndof": problem.ndof(), "mode": problem._azimuthal_mode_param_m.value,
            "bc_marker": problem._last_bc_setting, "residual": problem._get_solved_residual(),
            "activation": [(id(mesh), list(flags)) for mesh, flags in problem._dirichlet_activation_snapshot()],
            "actual_pins": q.actual_pins(problem), "process": self.process_record(problem)}

    def snapshot(self, problem):
        saved = super().snapshot(problem)
        try:
            self.budget.debit("coverage_calls")
            saved["activation"] = [(mesh, list(flags)) for mesh, flags in problem._dirichlet_activation_snapshot()]
            saved["mode_value"], saved["bc_marker"] = problem._azimuthal_mode_param_m.value, problem._last_bc_setting
            saved["solved_residual"] = problem._get_solved_residual()
            saved["eigen_caches"] = {name: q.snapshot_value_copy(getattr(problem, name)) for name in CACHES}
            solver = problem.get_eigen_solver()
            saved["solver_visible"] = {"solver": solver, "container": solver.matrix_manipulators,
                "members": tuple(solver.matrix_manipulators), "values": {
                    name: (hasattr(solver, name), q.snapshot_value_copy(getattr(solver, name, None))) for name in (
                        "real_contribution", "imag_contribution", "tol", "maxit", "ncv", "max_retries",
                        "use_pardiso", "exploit_proven_symmetry", "infinite_eigenvalue_cutoff", "shift",
                        "target_shift_offset", "last_symmetry_decision", "last_symmetry_decision_reason",
                        "last_assembly_was_complex")}}
        except BaseException as primary:
            try:
                super().release_snapshot(saved)
            except BaseException:
                try:
                    BaseException.add_note(primary,
                        "snapshot augmentation release failed; release completion UNKNOWN; restoration NOT_ATTEMPTED")
                except BaseException:
                    pass
            raise
        return saved

    def restore(self, problem, saved):
        import numpy as np
        # An init-marker load does not reset these mode-dependent flags. Restore
        # them BEFORE any baseline native load, pin application or renumbering.
        problem._azimuthal_mode_param_m.value = saved["mode_value"]
        problem._restore_dirichlet_activation(saved["activation"])
        problem._set_solved_residual(saved["solved_residual"], True, False)
        visible = saved["solver_visible"]

        def restore_visible():
            solver = problem.get_eigen_solver()
            if solver is not visible["solver"] or solver.matrix_manipulators is not visible["container"]:
                raise Refusal("original solver or manipulator container identity changed")
            solver.matrix_manipulators[:] = visible["members"]
            for name, (present, value) in visible["values"].items():
                if present:
                    setattr(solver, name, q.snapshot_value_copy(value))
                elif hasattr(solver, name):
                    delattr(solver, name)
            for name, value in saved["eigen_caches"].items():
                setattr(problem, name, q.snapshot_value_copy(value))

        restore_visible()
        super().restore(problem, saved)
        restore_visible()
        activation = problem._dirichlet_activation_snapshot()
        if (len(activation) != len(saved["activation"])
                or any(mesh is not old or list(flags) != old_flags for (mesh, flags), (old, old_flags)
                       in zip(activation, saved["activation"], strict=True))
                or problem._azimuthal_mode_param_m.value != saved["mode_value"]
                or problem._last_bc_setting != saved["bc_marker"]
                or problem._get_solved_residual() != saved["solved_residual"]
                or any(not np.array_equal(getattr(problem, name), value) for name, value in saved["eigen_caches"].items())):
            raise Refusal("recursive activation, marker, mode, residual or four caches were not restored")
        if self.assembly_failed:
            raise Refusal("native assembly-exception handler restoration remains unestablished")


def run_loaded(problem, d, backend, observation):
    """Common success/failure restoration seam, exercised with synthetic doubles."""
    # Retain partial fixed-action observations even when native entry fails.
    observation["fixed_two_pass"] = backend.bank.setdefault("fixed_two_pass", {})
    baseline = backend.signature(problem)
    anchor.compatible_signature(baseline, d["parent"]["baseline"])
    saved = backend.snapshot(problem)
    primary, before, bank = None, None, None
    try:
        compliance = backend.compliance(problem)
        if backend.signature(problem) != baseline:
            raise Refusal("baseline compliance changed the physical state")
        before = backend.measures(problem, d["case"])
        q.raw_checks(before, d["case"])
        if backend.signature(problem) != baseline:
            raise Refusal("baseline raw getters changed the state")
        bank = backend.search(problem)
        summary = inspect_pairs(bank, d["policy"]["backward_error_max"], d["policy"]["pairing_relative_max"],
                                budget=getattr(backend, "budget", None))
        if summary["own_left_work_error"] is not None:
            observation["returned_bank_diagnostics"] = summary
            refusal = Refusal("own-left gate work refused")
            refusal.add_note("own-left diagnostic failure: " + summary["own_left_work_error"])
            raise refusal
        observation.update(before=before, compliance=compliance, search=summary, current_baseline=baseline)
    except BaseException as error:  # noqa: BLE001 - restore after interrupts as well as solver errors.
        primary = error
        observation["search_or_capture_error"] = repr(error)
        available = getattr(backend, "bank", {})
        if ("returned_bank_diagnostics" not in observation and
                all(key in available for key in ("A", "M", "right_values", "right_vectors", "forced_zero_selector_audit"))):
            try:
                observation["returned_bank_diagnostics"] = inspect_pairs(available,
                    d["policy"]["backward_error_max"], d["policy"]["pairing_relative_max"],
                    own_left=False)
            except Exception as diagnostic_error:
                primary.add_note("available bank diagnostics refused: " + repr(diagnostic_error))
    finally:
        try:
            # Even interrupts attempt restoration. Any second failure remains
            # attached to the original right/adjoint/capture exception.
            backend.restore(problem, saved)
            if backend.signature(problem) != baseline:
                raise Refusal("full baseline state, pins, numbering, histories or visible state differs")
            after = backend.measures(problem, d["case"])
            q.raw_checks(after, d["case"])
            if before is not None and before != after:
                raise Refusal("restored five raw observables differ")
            if backend.signature(problem) != baseline:
                raise Refusal("restored raw getters changed the state")
            observation.update(after=after, full_physical_serialized_visible_restoration=True,
                               current_process=backend.process_evidence(saved))
        except BaseException as error:  # noqa: BLE001 - attach restoration failure to the primary error.
            observation["restoration_error"] = repr(error)
            if primary is None:
                primary = error
            else:
                primary.add_note("restoration failed: " + repr(error))
        finally:
            try:
                backend.release_snapshot(saved)
            except BaseException as error:  # noqa: BLE001 - retain the primary and release failure.
                if primary is None:
                    primary = error
                else:
                    primary.add_note("snapshot release failed: " + repr(error))
    if primary is not None:
        raise primary
    return bank


def bank_arrays(bank):
    import numpy as np
    arrays = {key: value for key, value in bank.items()
              if key in {"right_values", "right_vectors", "left_values", "left_vectors", "types"}}
    for name, matrix in {**{key: bank[key] for key in ("A", "M") if key in bank}, **bank.get("blocks", {})}.items():
        arrays.update({name + "_data": matrix.data, name + "_indices": matrix.indices, name + "_indptr": matrix.indptr})
    for role, key in (("right", "right_mass_action"), ("left", "adjoint_mass_action")):
        vectors = bank.get(role + "_vectors")
        if ("M" in bank and isinstance(vectors, np.ndarray) and vectors.ndim == 2
                and vectors.shape[1] == bank["M"].shape[0]):
            mass = bank["M"] if role == "right" else bank["M"].conj().T
            with np.errstate(over="ignore", invalid="ignore"):
                arrays[key] = np.asarray((mass @ vectors.T).T)
    return arrays


def basis_metadata(bank):
    """Labels and row origins remain interpretable when map capture refuses."""
    return {"schema": SCHEMA + "/basis", "ndof": bank["A"].shape[0] if "A" in bank else None,
        "dof_names": bank.get("names"), "dof_names_status": "AVAILABLE" if "names" in bank else "UNKNOWN",
        "types_array_key": "types" if "types" in bank else None,
        "forced_zero_selector_audit": bank.get("forced_zero_selector_audit"),
        "forced_zero_selector_status": "AVAILABLE" if "forced_zero_selector_audit" in bank else "UNKNOWN"}


def publish_arrays(custody, arrays, budget, deadline):
    import numpy as np
    if not arrays or any(not isinstance(value, np.ndarray) or value.dtype.hasobject or value.dtype.kind not in "biufc"
                         for value in arrays.values()):
        raise Refusal("array artifacts require numeric non-pickled storage")
    allowance = sum(value.nbytes for value in arrays.values()) + 4096 * (len(arrays) + 1)
    budget.debit("output_bytes", allowance)
    custody.verify()
    name, temporary = "current-m1.npz", ".current-m1.npz.pending"
    status = {"temporary": temporary, "temporary_complete": False, "publication_attempted": False,
              "published": False, "directory_fsync_completed": False, "identity_verified_after": False}
    custody.publications[name] = status
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=custody.fd)
    with os.fdopen(fd, "wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
        if os.fstat(stream.fileno()).st_size > allowance:
            raise Refusal("array output exceeded its reserved allowance")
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


def command_for(d, admission):
    return [sys.executable, str(ROOT / DRIVER), d["policy"]["case"]["path"], "--out", d["policy"]["output"],
        "--policy", d["policy_record"]["path"], "--policy-sha256", d["policy_record"]["sha256"],
        "--admission", admission["path"], "--admission-sha256", admission["sha256"], "--execute"]


def execute(d, admission_record, *, command, backend=None):
    if prepare(d["policy_record"]) != d or command != command_for(d, admission_record):
        raise Refusal("prepared metadata or consumed command changed")
    admission, reservation = admission_for(admission_record, d)
    backend = NativeBackend() if backend is None else backend
    fence = backend.preflight(reservation["resources"])
    q.require_atomic_publication()
    parent = d["parent"]
    for value in (parent["state"], parent["companions"]["msh"], parent["companions"]["geo_unrolled"], parent["cli"]["stdout"]):
        q.shared.bound(value)
    transcript = Path(parent["cli"]["stdout"]["path"]).read_text().splitlines()
    if not transcript or json.loads(transcript[-1]) != parent["cli"]["ack"]:
        raise Refusal("producer stdout differs from its bound acknowledgement")
    if (q.runner.state_mesh_references(Path(parent["state"]["path"])) != list(parent["current_exchange"])
            or q.runner.state_bc_cache_marker(Path(parent["state"]["path"])) != d["candidate"]["bc_marker"]
            or os.getpid() == parent["root"].get("native_pid")):
        raise Refusal("current stream identity, marker or separate process differs")
    output = q.output_path(d["policy"]["output"])
    deadline = min((d["policy"]["not_after_utc"], admission["not_after_utc"], reservation["not_after_utc"]), key=datetime.fromisoformat)
    budget = Budget(d, admission_record, admission, reservation)
    directory = q.DirectoryCustody.open(output.parent, d["policy"]["output_identity"]["parent"])
    custody, observation, artifact, map_record, basis_record = None, {}, None, None, None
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
            "timestamp": datetime.now(UTC).isoformat(), "policy": d["policy_record"], "native_qualified": False},
            jsonl=True, not_after_utc=deadline)
        startup = q.record(output / "progress.jsonl")
        source = {"candidate": {"state": parent["state"], "companions": {
            "msh": parent["companions"]["msh"], "geo_unrolled": parent["companions"]["geo_unrolled"],
            "stored_path": next(iter(parent["current_exchange"]))}}}
        owned = q.copy_inputs(source, output / "owned-inputs")
        with backend.session(d, output / "solver", budget) as problem:
            if backend.runtime_fence != fence:
                raise Refusal("runtime fences changed after startup")
            observation["coverage"] = backend.load(problem, d, Path(owned["state"]["path"]), owned)
            primary = None
            try:
                bank = run_loaded(problem, d, backend, observation)
            except BaseException as error:  # noqa: BLE001 - preserve returned banks after interrupts.
                primary = error
                bank = getattr(backend, "bank", {})
            # Preserve every returned bank even if matching, capture or the
            # second search fails. These artifacts remain unqualified.
            try:
                if any(key != "fixed_two_pass" for key in bank):
                    metadata = basis_metadata(bank)
                    budget.debit("output_bytes", len((json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()))
                    custody.exclusive("current-m1-basis.json", metadata, not_after_utc=deadline)
                    basis_record = q.record(output / "current-m1-basis.json")
                if bank_arrays(bank):
                    artifact = publish_arrays(custody, bank_arrays(bank), budget, deadline)
                if "interface_map" in bank:
                    mapping = {**bank["interface_map"], "dof_names": bank["names"],
                        "forced_zero_selector_audit": bank["forced_zero_selector_audit"],
                        "map_getters_preserved_full_signature": bank.get("map_getters_preserved_full_signature", False)}
                    budget.debit("output_bytes", len((json.dumps(mapping, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()))
                    custody.exclusive("current-m1-interface-map.json", mapping, not_after_utc=deadline)
                    map_record = q.record(output / "current-m1-interface-map.json")
            except BaseException as error:  # noqa: BLE001 - preserve the earlier search/restoration error.
                if primary is None:
                    primary = error
                else:
                    primary.add_note("returned bank preservation failed: " + repr(error))
            if primary is not None:
                raise primary
        summary = observation["search"]
        complete = summary["right_returned_count"] == summary["left_returned_count"] == 8
        accepted = complete and summary["uniquely_matched_count"] == summary["accepted_pair_count"] == 8
        audit = budget.audit_records(required=True)
        result = {"schema": SCHEMA + "/result", "algorithm": ALGORITHM,
            "native_qualified": accepted, "search_observation": observation,
            "all_requested_roots_returned": complete, "returned_count": summary["returned_count"], "requested_count": 8,
            "right_returned_count": summary["right_returned_count"], "left_returned_count": summary["left_returned_count"],
            "uniquely_matched_count": summary["uniquely_matched_count"], "accepted_pair_count": summary["accepted_pair_count"],
            "missing_root_cause": None if complete else "UNKNOWN", "parent": d["policy"]["parent"],
            "producer_source": parent.get("producer_source", anchor.PRODUCER),
            "parent_kind": parent.get("parent_kind", "reconstruction"),
            "consumer_source": d["component"], "policy": d["policy_record"],
            "admission": admission_record, "startup": startup, "arrays": artifact, "interface_map": map_record, "basis": basis_record,
            "array_publication_receipt": copy.deepcopy(custody.publications["current-m1.npz"]),
            "lifecycle_debits": budget.used, **audit, "whole_allowance_spent": True, "refunds": False,
            "process_pid": os.getpid(), "assembly_artifacts": "native matrix-cache identity restoration unestablished; process teardown required",
            "artifact_status": "candidate_pending_successful_return_and_process_exit", **NONCLAIMS}
        source_contract(d["policy"], q.runner.component_revision(ROOT), q.runner.pyoomph_revision())
        anchor.parent_contract(d["policy"]["parent"], d["policy"]["case"], d["case"])
        custody.exclusive("current-m1-result.json", result, not_after_utc=deadline,
            bound_records=(startup, artifact, map_record, basis_record, parent["state"], parent["companions"]["msh"],
                parent["companions"]["geo_unrolled"], parent["cli"]["stdout"], owned["state"], owned["msh"],
                owned["geo_unrolled"], audit["spent_claim"], audit["ledger"]))
        result["publication_receipt"] = copy.deepcopy(custody.publications["current-m1-result.json"])
        return result
    except BaseException as error:
        if budget.claim_created:
            failure = q.diagnostic_value({"schema": SCHEMA + "/failure", "native_qualified": False,
                "error": repr(error), "notes": getattr(error, "__notes__", []), "observations": observation,
                "arrays": artifact, "interface_map": map_record, "basis": basis_record, "lifecycle_debits": budget.used,
                **budget.audit_records(), "whole_allowance_spent": True, "refunds": False,
                "output_publications": custody.publications if custody is not None else {}})
            try:
                if custody is None:
                    raise Refusal("owned output unavailable")
                custody.exclusive("current-m1-failure.json", failure)
            except (ValueError, OSError, TypeError):
                try:
                    directory.exclusive("m1-" + d["policy"]["action_id"] + ".spent.failure.json", failure, named=False)
                except (ValueError, OSError, TypeError) as cleanup:
                    error.add_note("failure publication unavailable: " + repr(cleanup))
        raise
    finally:
        if custody is not None:
            custody.close()
        directory.close()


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
            raise Refusal("CLI case/output differ from policy")
        if options.check:
            if options.admission is not None or options.admission_sha256 is not None:
                raise Refusal("metadata checking grants no admission")
            print(json.dumps({"metadata_checked": True, "binary_integrity_verified": False, "native_admission": False}))
            return 0
        record = {"path": options.admission, "sha256": options.admission_sha256}
        result = execute(d, record, command=[sys.executable, str(ROOT / DRIVER), *arguments])
        print(json.dumps({"schema": SCHEMA + "/ack", "native_qualified": result["native_qualified"],
            "all_requested_roots_returned": result["all_requested_roots_returned"],
            "returned_count": result["returned_count"], "requested_count": 8,
            "right_returned_count": result["right_returned_count"], "left_returned_count": result["left_returned_count"],
            "uniquely_matched_count": result["uniquely_matched_count"], "accepted_pair_count": result["accepted_pair_count"],
            "publication_receipt": result["publication_receipt"], "acceptance_requires_process_exit_zero": True,
            "root_acceptance_required": True}))
        return 0 if result["native_qualified"] else 1
    except (ValueError, OSError, TypeError, KeyError, RuntimeError, AttributeError) as error:
        print("current m1 search refused: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
