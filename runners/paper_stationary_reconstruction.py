"""Check-only reconstruction of a new current-build AZ stationary object.

The retained stream is candidate data, not a compatible ordinary restart.
Metadata preparation imports no native package. Execution needs a separately
bound finite reservation and preserves both producer and current identities.
Warm and cold reconstruct separate Problem instances in the same interpreter;
neither load establishes fresh OS-process or original-process equivalence.
"""

from __future__ import annotations

import argparse
import ast
import copy
import errno
import hashlib
import io
import json
import math
import os
import re
import stat
import sys
import zlib
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from problems import paper_bubble as model
from runners import paper_corner_transition as corner
from runners import paper_final_state_qualification as final
from runners import paper_same_bond_remesh as shared
from runners import run_paper_case as runner

SCHEMA = "herrada-stationary-reconstruction-v1"
KIND = "current_build_az_stationary_reconstruction"
DRIVER = "runners/paper_stationary_reconstruction.py"
Refusal = shared.Refusal


def snapshot_value_copy(value):
    """Copy only bounded immutable values or exact empty simple numeric arrays."""
    kind = type(value)
    if value is None or kind is bool:
        return value
    if kind is int and value.bit_length() <= 4096:
        return value
    if kind is str and len(value) <= 4096:
        return value
    if kind is float and math.isfinite(value):
        return value
    if kind is complex and math.isfinite(value.real) and math.isfinite(value.imag):
        return value
    # Native entry has already imported numpy; metadata preparation must not.
    numpy = sys.modules.get("numpy")
    if numpy is not None and kind is numpy.ndarray:
        dtype = value.dtype
        if (value.size == 0 and dtype.kind in "biufc" and not dtype.hasobject
                and dtype.fields is None and dtype.subdtype is None and dtype.metadata is None):
            return numpy.ndarray.copy(value, order="K")
    raise Refusal("snapshot copy requires bounded immutable value or exact empty numeric array")
SOURCE_KEYS = {"source_commit", "driver_sha256", "pyoomph_commit", "native_core_sha256"}
POLICY_KEYS = {"schema", "action_id", "catalog", "candidate_id", "case", "attempt",
               "output", "output_identity", "not_after_utc", *SOURCE_KEYS}
CANDIDATE_KEYS = {"case", "packet", "manifest", "state", "companions", "layout",
                  "bc_marker", "parent_root", "template"}
TEMPLATE = {"class": "PaperTwoPhaseMesh", "mesh_mode": "tris",
            "macro_policy": "current_a186_auto", "base_ordering": "stored_msh_order"}
CAPS = {"construct", "initialise", "load_state", "save_state", "snapshot", "restore",
        "get_residuals", "measure_calls", "signature_calls", "bc_calls", "coverage_calls",
        "replay_unrefine", "replay_refine", "stream_records", "storage_values"}
CAPS |= {"array_decode_calls", "encoded_array_bytes", "decode_buffer_allowance_bytes",
         "decoded_array_bytes"}
FORBIDDEN = ("solve", "run", "force_remesh", "solve_eigenproblem", "arclength_continuation",
             "activate_bifurcation_tracking", "unsteady_newton_solve", "steady_newton_solve",
             "newton_solve", "adaptive_unsteady_newton_solve",
             "doubly_adaptive_unsteady_newton_solve", "adapt", "_adapt", "refine_uniformly",
             "unrefine_uniformly", "refine_eigenfunction", "output", "plot", "_arc_length_step",
             "shift_time_values", "actions_before_eigen_solve", "_start_bifurcation_tracking",
             "assemble_eigenproblem_matrices", "actions_before_newton_solve",
             "actions_before_remeshing", "actions_after_transient_solve")
NONCLAIMS = ("Old/current topology and operator equivalence are unestablished.",
             "No branch, spectral, fold, mode or dynamic-history qualification is emitted.",
             "This object is not an ordinary_final or ca_child restart.",
             ("Warm/cold use separate Problem instances in the same interpreter; fresh OS-process "
              "and original-process equivalence are unestablished."))
PROCESS_SCOPE = {"problem_instances": "separate", "interpreter": "shared",
                 "fresh_os_process": False, "original_process_equivalence": "unestablished"}


def sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def record(path):
    return {"path": str(path), "sha256": runner.sha256_file(path)}


def read_bound(value):
    return shared.read_object(shared.bound(value))


def object_value(value, role):
    if not isinstance(value, dict):
        raise Refusal(role + " must be an object")
    return value


def output_path(value):
    """Bind literal canonical spelling before any normalising Path operation."""
    path = shared.canonical(value, exists=False)
    checked = runner.validate_output_path(path, ROOT)
    if str(checked) != value:
        raise Refusal("output must use its literal canonical absolute path")
    return checked


def artifact(value):
    """Check a binary declaration without opening its payload during preparation."""
    shared.exact(value, {"path", "sha256"}, "artifact")
    if not sha(value["sha256"]):
        raise Refusal("artifact requires SHA-256")
    return shared.canonical(value["path"], exists=False)


def verify_source(component):
    runner.require_clean_source(component)
    if runner.component_revision(ROOT) != component:
        raise Refusal("live source changed")
    raw = (ROOT / DRIVER).read_bytes()
    if runner._git(ROOT, "show", f"{component['head']}:{DRIVER}") != raw:
        raise Refusal("reconstruction driver must be committed with exact bytes")
    return hashlib.sha256(raw).hexdigest()


def source_contract(policy, component, environment):
    runner.require_clean_source(component)
    runner.require_pinned_environment(environment)
    expected = {"source_commit": component["head"], "driver_sha256": verify_source(component),
                "pyoomph_commit": model.PYOOMPH_COMMIT,
                "native_core_sha256": environment["native_core"]["sha256"]}
    if any(policy.get(key) != value for key, value in expected.items()):
        raise Refusal("current source/environment binding differs")


def validate_layout(layout):
    shared.exact(layout, {"ndof", "mode_setup", "base_mode", "dof_names",
                          "dof_layout_sha256"}, "AZ layout")
    names = layout["dof_names"]
    if (type(layout["ndof"]) is not int or layout["ndof"] <= 0
            or layout["mode_setup"] != "azimuthal" or type(layout["base_mode"]) is not int
            or layout["base_mode"] != 0 or not sha(layout["dof_layout_sha256"])
            or not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
            or not {"globals/U", "gas_volume/pressure", "liquid/velocity_phi",
                    "gas/velocity_phi"}.issubset(names)):
        raise Refusal("requires exact complete AZ m=0 layout")


def prepare(policy_record, *, component=None, environment=None):
    """Validate JSON authority only; raw state/mesh integrity is still pending."""
    policy = shared.exact(read_bound(policy_record), POLICY_KEYS, "reconstruction policy")
    if policy["schema"] != SCHEMA:
        raise Refusal("unsupported reconstruction policy")
    shared.identifier(policy["action_id"])
    shared.check_time(policy["not_after_utc"])
    component = runner.component_revision(ROOT) if component is None else component
    environment = runner.pyoomph_revision() if environment is None else environment
    source_contract(policy, component, environment)
    catalog = shared.exact(read_bound(policy["catalog"]), {"schema", "candidates"}, "catalog")
    if (catalog["schema"] != SCHEMA + "/catalog"
            or not isinstance(catalog["candidates"], dict)
            or set(catalog["candidates"]) != {"I", "III"}
            or not isinstance(policy["candidate_id"], str)
            or policy["candidate_id"] not in catalog["candidates"]):
        raise Refusal("catalog must bind exactly the two named candidates")
    candidate = shared.exact(catalog["candidates"][policy["candidate_id"]],
                             CANDIDATE_KEYS, "candidate")
    case = model.validate_case(read_bound(policy["case"]))
    if (candidate["case"] != policy["case"] or case["physics"]["problem"] != "finite_gas_bubble"
            or case["mesh"]["template"] != TEMPLATE["class"]
            or candidate["template"] != TEMPLATE
            or any(case["tolerances"][key] != value for key, value in shared.GATES.items())):
        raise Refusal("requires the exact declared finite-gas case, template and five gates")
    validate_layout(candidate["layout"])
    if (not isinstance(candidate["bc_marker"], str)
            or candidate["bc_marker"] not in {"init", "transient", "stationary"}):
        raise Refusal("literal BC marker is missing")
    artifact(candidate["state"])
    packet = read_bound(candidate["packet"])
    manifest = read_bound(candidate["manifest"])
    roundtrip = object_value(packet.get("roundtrip"), "candidate roundtrip")
    stage = object_value(packet.get("stage"), "candidate stage")
    historical = object_value(manifest.get("pyoomph"), "historical pyoomph")
    historical_core = object_value(historical.get("native_core"), "historical native_core")
    if (packet.get("schema") != runner.RESUME_SCHEMA
            or packet.get("parent_manifest") != candidate["manifest"]
            or packet.get("case_sha256") != policy["case"]["sha256"]
            or manifest.get("case_sha256") != policy["case"]["sha256"]
            or packet.get("azimuthal_stability") is not True
            or manifest.get("azimuthal_stability") is not True
            or packet.get("state") != {**candidate["state"], "format": "portable_file"}
            or roundtrip.get("layout") != candidate["layout"]):
        raise Refusal("candidate metadata does not bind its own AZ producer and final state")
    if (not re.fullmatch(r"[0-9a-f]{40}", str(manifest.get("component_commit", "")))
            or historical.get("commit") != model.PYOOMPH_COMMIT
            or not sha(historical_core.get("sha256"))):
        raise Refusal("historical source/build identity is incomplete")
    if (stage.get("kind") != "completed_polish" or stage.get("bc_mode") != candidate["bc_marker"]
            or type(stage.get("ca_in")) not in (int, float)
            or stage.get("ca_in") != case["physics"]["ca_in"]
            or type(stage.get("bond")) not in (int, float)
            or stage.get("bond") != case["physics"]["bond"]):
        raise Refusal("candidate final controls or literal marker differ")
    parent = shared.canonical(candidate["parent_root"], directory=True)
    if Path(candidate["packet"]["path"]).parent != Path(candidate["state"]["path"]).parent:
        raise Refusal("candidate must bind its own portable checkpoint")
    companions = shared.exact(candidate["companions"], {"msh", "geo_unrolled", "stored_path"},
                              "independent curved companions")
    msh, geo = artifact(companions["msh"]), artifact(companions["geo_unrolled"])
    if (msh.suffix != ".msh" or geo != msh.with_suffix(".geo_unrolled")
            or not isinstance(companions["stored_path"], str)
            or not companions["stored_path"] or Path(companions["stored_path"]).is_absolute()
            or packet.get("meshes") != [{**companions["msh"],
                                         "stored_path": companions["stored_path"]}]):
        raise Refusal("both independently bound companions must belong to the encoded template")
    for value in (candidate["state"], candidate["packet"], candidate["manifest"],
                  companions["msh"], companions["geo_unrolled"]):
        if not artifact(value).is_relative_to(parent):
            raise Refusal("candidate artifact escapes immutable parent custody")
    output = output_path(policy["output"])
    for protected in (ROOT, parent):
        if output.is_relative_to(protected) or protected.is_relative_to(output):
            raise Refusal("output overlaps source or original parent")
    attempt = read_bound(policy["attempt"])
    expected_attempt = {"schema": SCHEMA + "/attempt", "action_id": policy["action_id"],
                        "case": policy["case"], "output": str(output),
                        "runner": str(ROOT / DRIVER),
                        **{key: policy[key] for key in SOURCE_KEYS}}
    if attempt != expected_attempt or Path(policy["attempt"]["path"]).parent != output.parent:
        raise Refusal("attempt must bind this exact source, case, runner and output")
    identity = policy["output_identity"]
    shared.exact(identity, {"mode", "parent", "directory"}, "output identity")
    if (not isinstance(identity["mode"], str) or identity["mode"] not in {"absent", "precreated_empty"}
            or shared.directory_identity(output.parent) != identity["parent"]):
        raise Refusal("output parent identity changed")
    if identity["mode"] == "absent":
        if output.exists() or identity["directory"] is not None:
            raise Refusal("output is already occupied")
    elif (not output.is_dir() or any(output.iterdir())
          or shared.directory_identity(output, timestamps=True) != identity["directory"]):
        raise Refusal("precreated output identity or emptiness differs")
    return {"schema": SCHEMA + "/prepared", "policy_record": copy.deepcopy(policy_record),
            "policy": policy, "candidate": candidate, "packet": packet, "manifest": manifest,
            "case": case, "component": component, "environment": environment,
            "metadata_checked": True, "binary_integrity_verified": False,
            "native_qualified": False, "native_admission": False}


def admission_for(record_value, declaration):
    admission = shared.exact(read_bound(record_value),
                             {"schema", "policy", "reservation", "not_after_utc"}, "admission")
    if (admission["schema"] != SCHEMA + "/admission"
            or admission["policy"] != declaration["policy_record"]):
        raise Refusal("execution requires a separately bound admission")
    policy_deadline = declaration["policy"]["not_after_utc"]
    shared.check_time(policy_deadline)
    shared.check_time(admission["not_after_utc"])
    if datetime.fromisoformat(admission["not_after_utc"]) > datetime.fromisoformat(policy_deadline):
        raise Refusal("admission deadline exceeds the policy deadline")
    reservation = shared.exact(read_bound(admission["reservation"]),
        {"schema", "policy", "whole_allowance_reserved", "caps", "resources", "decoder_limits",
         "prior_expenditure", "historical_totals", "not_after_utc"}, "root reservation")
    if (reservation["schema"] != SCHEMA + "/reservation"
            or reservation["policy"] != declaration["policy_record"]
            or reservation["whole_allowance_reserved"] is not True
            or not isinstance(reservation["prior_expenditure"], dict)
            or not isinstance(reservation["historical_totals"], dict)):
        raise Refusal("finite root reservation is unbound")
    shared.check_time(reservation["not_after_utc"])
    if datetime.fromisoformat(reservation["not_after_utc"]) > datetime.fromisoformat(policy_deadline):
        raise Refusal("reservation deadline exceeds the policy deadline")
    caps = shared.exact(reservation["caps"], CAPS, "finite operation caps")
    if any(type(value) is not int or value <= 0 for value in caps.values()):
        raise Refusal("every operation requires a finite positive cap")
    limits = shared.exact(reservation["decoder_limits"],
        {"max_encoded_bytes", "max_decoded_bytes", "max_header_bytes"}, "array decoder limits")
    if (any(type(value) is not int or value <= 0 for value in limits.values())
            or limits["max_header_bytes"] > limits["max_decoded_bytes"]):
        raise Refusal("array allocation limits remain unbound")
    resources = shared.exact(reservation["resources"],
                             {"reservation_id", "host", "cpus", "memory_bytes"}, "resources")
    shared.identifier(resources["reservation_id"])
    cpus = resources["cpus"]
    if (not isinstance(resources["host"], str) or not resources["host"]
            or not isinstance(cpus, list) or not cpus
            or any(type(cpu) is not int or cpu < 0 for cpu in cpus) or len(set(cpus)) != len(cpus)
            or type(resources["memory_bytes"]) is not int or resources["memory_bytes"] <= 0):
        raise Refusal("resources remain unbound")
    return admission, reservation


class Budget:
    """Debit before entering each observed native boundary, without refunds."""

    def __init__(self, d, admission_record, admission, reservation):
        self.d, self.admission_record = d, admission_record
        self.admission, self.reservation = admission, reservation
        self.decoder_limits = reservation["decoder_limits"]
        self.used = dict.fromkeys(CAPS, 0)
        self.events = []
        self.claim = None
        self.claim_created = False

    def claim_once(self):
        directory = Path(self.d["policy"]["attempt"]["path"]).parent
        self.path = directory / ("reconstruction-" + self.d["policy"]["action_id"] + ".spent.json")
        shared.exclusive(self.path, {"schema": SCHEMA + "/spent", "policy": self.d["policy_record"],
            "admission": self.admission_record, "caps": self.reservation["caps"],
            "whole_allowance_spent": True, "refunds": False})
        self.claim_created = True
        self.claim = record(self.path)
        self.ledger = self.path.with_suffix(".jsonl")
        fd = os.open(self.ledger, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        os.close(fd)

    def debit(self, operation, units=1):
        if self.claim is None:
            raise Refusal("native debit before permanent allowance claim")
        shared.check_time(self.d["policy"]["not_after_utc"])
        admission, reservation = admission_for(self.admission_record, self.d)
        if admission != self.admission or reservation != self.reservation:
            raise Refusal("operational authority changed")
        if operation not in CAPS or type(units) is not int or units < 0:
            raise Refusal("unsupported operation debit")
        if self.used[operation] + units > self.reservation["caps"][operation]:
            raise Refusal("operation cap exhausted before call: " + operation)
        self.used[operation] += units
        event = {"sequence": len(self.events), "operation": operation, "units": units,
                 "used": self.used[operation], "before_call": True,
                 "at": datetime.now(UTC).isoformat().replace("+00:00", "Z")}
        fd = os.open(self.ledger, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        with os.fdopen(fd, "a") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.events.append(event)


def unique_names(actual, expected, role):
    if (len(actual) != len(set(actual)) or len(expected) != len(set(expected))
            or sorted(actual) != sorted(expected)):
        raise Refusal(role + " missing, extra or duplicate names")


def keyed_blocks(keys, lengths, data, width, role):
    """Bijective keyed storage, with exact block sizes and finite coefficients."""
    import numpy as np

    k, lens, values = np.asarray(keys), np.asarray(lengths), np.asarray(data)
    if (k.ndim != 2 or k.shape[1] != width or k.dtype.kind not in "iu" or np.any(k < 0)
            or lens.shape != (len(k),) or lens.dtype.kind not in "iu"
            or values.ndim != 1 or values.dtype.kind != "f" or np.any(lens < 0)
            or sum(int(length) for length in lens) != len(values) or not np.isfinite(values).all()):
        raise Refusal(role + " malformed storage blocks")
    result, offset = {}, 0
    for key, length in zip(k, lens, strict=True):
        key, length = tuple(int(v) for v in key), int(length)
        if key in result:
            raise Refusal(role + " duplicate structural key")
        if length > len(values) - offset:
            raise Refusal(role + " storage block exceeds its remaining coefficients")
        block = values[offset:offset + length]
        result[key] = (length, block.dtype.str, block.tobytes())
        offset += length
    if offset != len(values):
        raise Refusal(role + " has unconsumed storage coefficients")
    return result


def refinement_recipe(roots, lengths, data):
    """Validate the entire encoded preorder before native refinement is entered."""
    import numpy as np

    roots, lengths, data = map(np.asarray, (roots, lengths, data))
    if (roots.ndim != 1 or roots.dtype.kind not in "iu"
            or lengths.shape != roots.shape or lengths.dtype.kind not in "iu"
            or data.ndim != 1 or data.dtype.kind not in "iu"
            or np.any(roots < 0) or len(set(map(int, roots))) != len(roots)
            or np.any(lengths < 1) or sum(int(length) for length in lengths) != len(data)):
        raise Refusal("malformed or duplicate refinement roots")
    result, offset = {}, 0
    for root, length in zip(roots, lengths, strict=True):
        if int(length) > len(data) - offset:
            raise Refusal("refinement recipe exceeds its remaining encoded data")
        tree = tuple(int(v) for v in data[offset:offset + int(length)])
        pending = 1
        for sons in tree:
            if pending <= 0 or sons not in (0, 2, 4, 8):
                raise Refusal("invalid or trailing refinement recipe")
            pending += sons - 1
        if pending:
            raise Refusal("truncated refinement recipe")
        result[int(root)] = tree
        offset += int(length)
    if offset != len(data):
        raise Refusal("unconsumed refinement recipe data")
    return result


class ReadObserver:
    """Observe reads while the underlying DumpFile retains metadata authority."""

    def __init__(self, state, budget):
        self.state, self.budget, self.events = state, budget, []

    def __getattr__(self, name):
        return getattr(self.state, name)

    @property
    def version(self):
        return self.state.version

    @version.setter
    def version(self, value):
        self.state.version = value

    @property
    def compression_level(self):
        return self.state.compression_level

    @compression_level.setter
    def compression_level(self, value):
        self.state.compression_level = value

    @property
    def sharding(self):
        return self.state.sharding

    @sharding.setter
    def sharding(self, value):
        self.state.sharding = value

    def read(self, kind, getter, setter):
        self.budget.debit("stream_records")
        if kind == "numpy":
            value = setter(self.decode_array())
        else:
            self.budget.debit("storage_values")
            value = getattr(self.state, kind + "_data")(getter, setter)
        self.events.append((kind, value))
        return value

    def decode_array(self):
        """Bound format decoding separately from coefficient allocation and setters.

        a186 writes numeric NPY arrays directly (with an outer singleton) or
        length-prefixed zlib-compressed NPY arrays. Object/pickled arrays and
        unsupported headers are refused by this consumer.
        """
        import numpy as np

        self.budget.debit("array_decode_calls")
        limits = self.budget.decoder_limits
        stream, encoded = self.state.file, 0

        def read(count, *, from_input=True):
            nonlocal encoded
            if type(count) is not int or count < 0:
                raise Refusal("invalid encoded array byte count")
            if from_input:
                if encoded + count > limits["max_encoded_bytes"]:
                    raise Refusal("encoded array exceeds its byte limit")
                self.budget.debit("encoded_array_bytes", count)
                encoded += count
            value = stream.read(count)
            if len(value) != count:
                raise Refusal("truncated encoded array")
            return value

        compressed = self.state.compression_level is not None
        if compressed:
            length = int.from_bytes(read(8), "little", signed=True)
            payload = read(length)
            # This is a conservative per-entry decompression allowance, spent
            # before the decoder; it is not an observed decoded byte count.
            self.budget.debit("decode_buffer_allowance_bytes", limits["max_decoded_bytes"])
            decoder = zlib.decompressobj()
            decoded = decoder.decompress(payload, limits["max_decoded_bytes"])
            if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
                raise Refusal("compressed array exceeds its decoded limit or has trailing data")
            stream = io.BytesIO(decoded)
        prefix = read(8, from_input=not compressed)
        if prefix[:6] != b"\x93NUMPY" or prefix[6:] not in (b"\x01\x00", b"\x02\x00"):
            raise Refusal("unsupported numeric array format")
        header_length = int.from_bytes(read(2 if prefix[6] == 1 else 4,
                                            from_input=not compressed), "little")
        if header_length > limits["max_header_bytes"]:
            raise Refusal("array header exceeds its allocation limit")
        header = ast.literal_eval(read(header_length, from_input=not compressed).decode("latin1"))
        shared.exact(header, {"descr", "fortran_order", "shape"}, "array header")
        shape, dtype = header["shape"], np.dtype(header["descr"])
        if (not isinstance(shape, tuple) or any(type(n) is not int or n < 0 for n in shape)
                or type(header["fortran_order"]) is not bool or dtype.hasobject
                or dtype.kind not in "biufc" or (not compressed and (not shape or shape[0] != 1))):
            raise Refusal("unsupported array shape or numeric dtype")
        count = math.prod(shape)
        size = count * dtype.itemsize
        if size > limits["max_decoded_bytes"]:
            raise Refusal("array coefficients exceed allocation limit")
        self.budget.debit("decoded_array_bytes", size)
        self.budget.debit("storage_values", count)
        raw = read(size, from_input=not compressed)
        value = np.frombuffer(raw, dtype=dtype).copy().reshape(
            shape, order="F" if header["fortran_order"] else "C")
        if compressed and stream.read(1):
            raise Refusal("trailing decoded array bytes")
        return value if compressed else value[0]

    def int_data(self, getter, setter):
        return self.read("int", getter, setter)

    def float_data(self, getter, setter):
        return self.read("float", getter, setter)

    def string_data(self, getter, setter):
        return self.read("string", getter, setter)

    def numpy_data(self, getter, setter):
        return self.read("numpy", getter, setter)


class EventReader:
    def __init__(self, events):
        self.events, self.index = events, 0

    def take(self, kind):
        if self.index >= len(self.events) or self.events[self.index][0] != kind:
            raise Refusal("encoded record sequence differs")
        result = self.events[self.index][1]
        self.index += 1
        if kind == "int" and (type(result) is not int or result < 0):
            raise Refusal("negative or invalid encoded record count")
        return result

    def tracers(self, expected):
        names, blocks = [], {}
        for _ in range(self.take("int")):
            name = self.take("string")
            names.append(name)
            blocks[name] = (self.take("numpy"), self.take("numpy"))
        unique_names(names, expected, "tracer")
        return blocks


def check_ode_events(events, expected):
    reader, names = EventReader(events), []
    for _ in range(reader.take("int")):
        name = reader.take("string")
        names.append(name)
        histories = reader.take("int")
        if name not in expected or histories != expected[name]:
            raise Refusal("ODE field or history length differs")
        for _ in range(histories):
            value = reader.take("float")
            if not math.isfinite(value):
                raise Refusal("nonfinite ODE history")
    unique_names(names, sorted(expected), "ODE field")
    if names != sorted(expected) or reader.index != len(events):
        raise Refusal("ODE field order or trailing data differs")


def check_interface_events(events, meshes, version):
    """Check the read sequence before pending dictionaries can hide duplicates."""
    reader, names, blocks = EventReader(events), [], {}
    if not version(0, 1, 4):
        raise Refusal("state has no encoded interface storage")
    for _ in range(reader.take("int")):
        name = reader.take("string")
        names.append(name)
        blocks[name] = tuple(reader.take("numpy") for _ in range(3))
    unique_names(names, meshes, "interface")
    if not version(0, 1, 6):
        if any(mesh._tracers for mesh in meshes.values()):
            raise Refusal("state has no encoded interface tracers")
    else:
        tracer_meshes = []
        for _ in range(reader.take("int")):
            name = reader.take("string")
            tracer_meshes.append(name)
            if name not in meshes:
                raise Refusal("unknown interface tracer mesh")
            reader.tracers(meshes[name]._tracers)
        unique_names(tracer_meshes, meshes, "interface tracer mesh")
    # The following global-parameter record is outside this observer's scope.
    return blocks


@contextmanager
def patched(target, name, replacement):
    """Restore the exact inherited/own attribute relation on every exit."""
    own = name in vars(target)
    old = getattr(target, name)
    setattr(target, name, replacement)
    try:
        yield old
    finally:
        if own:
            setattr(target, name, old)
        else:
            delattr(target, name)


class Coverage:
    """Consumer-scoped checks around pinned a186 Python read seams."""

    def __init__(self, budget, meshstate):
        self.budget, self.ms = budget, meshstate
        self.observer = None
        self.mesh_names, self.mesh_end, self.receipts = [], 0, []

    def bulk(self, original, mesh, state):
        values = [state.numpy_data(lambda: 0, lambda value: value) for _ in range(9)]
        names = ("roots", "sig_lens", "sig_data", "node_keys", "node_lens", "node_data",
                 "elem_keys", "elem_lens", "elem_data")
        stored = dict(zip(names, values, strict=True))
        recipe = refinement_recipe(*values[:3])
        expected_nodes = keyed_blocks(*values[3:6], 3, "bulk node")
        expected_elements = keyed_blocks(*values[6:9], 2, "bulk element")

        class Buffered:
            def __init__(self):
                self.index = 0

            def numpy_data(self, getter, setter):
                value = values[self.index]
                self.index += 1
                return setter(value)

        original(mesh, Buffered())
        self.budget.debit("coverage_calls")
        current = self.ms._local_contribution(mesh)
        if (refinement_recipe(current["roots"], current["sig_lens"], current["sig_data"]) != recipe
                or keyed_blocks(current["node_keys"], current["node_lens"],
                                current["node_data"], 3, "current bulk node") != expected_nodes
                or keyed_blocks(current["elem_keys"], current["elem_lens"],
                                current["elem_data"], 2, "current bulk element") != expected_elements):
            raise Refusal("bulk storage coverage or loaded history differs")
        self.receipts.append({"mesh": mesh.get_full_name(), "nodes": len(expected_nodes),
                              "elements": len(expected_elements), "roots": len(stored["roots"]),
                              "encoded_record_coverage": True})

    def mesh(self, original, mesh, state, **kwargs):
        if state.save:
            return original(mesh, state, **kwargs)
        name = mesh.get_full_name()
        if self.observer is not state or not state.events or state.events[-1] != ("string", name):
            raise Refusal("mesh name does not match the consumed stream")
        self.mesh_names.append(name)
        start = len(state.events)
        result = original(mesh, state, **kwargs)
        if hasattr(mesh, "get_element"):
            element = mesh.get_element()
            _, fields = element._ode_elem_to_numpy()
            expected = {field: element.internal_data_pt(index).ntstorage()
                        for field, index in fields.items()}
            if any(element.internal_data_pt(index).nvalue() != 1 for index in fields.values()):
                raise Refusal("non-scalar ODE storage")
            check_ode_events(state.events[start:], expected)
        else:
            reader = EventReader(state.events[start:])
            for _ in range(9):
                reader.take("numpy")
            tracers = reader.tracers(mesh._tracers)
            self.check_tracers(mesh, tracers, state.version_at_least(0, 1, 3))
            if reader.index != len(reader.events):
                raise Refusal("trailing bulk tracer records")
        self.mesh_end = len(state.events)
        return result

    def check_tracers(self, mesh, stored, with_history):
        import numpy as np

        unique_names(list(stored), list(mesh._tracers), "loaded tracer")
        for name, arrays in stored.items():
            self.budget.debit("coverage_calls")
            collection = mesh.get_tracers(name, error_on_missing=True)
            current = collection._save_state(with_history)
            if len(current) != 2 or any(np.asarray(old).dtype != np.asarray(new).dtype
                    or not np.array_equal(old, new) for old, new in zip(arrays, current, strict=True)):
                raise Refusal("tracer values, ownership or full history differ")

    def field_fingerprint(self, problem):
        """Fingerprint transferred coefficients before current-model BC reapplication."""
        import numpy as np

        result = {}

        def arrays(values):
            return [{"shape": list(np.asarray(value).shape), "dtype": str(np.asarray(value).dtype),
                     "sha256": hashlib.sha256(np.asarray(value).tobytes()).hexdigest()}
                    for value in values]

        for name, mesh in sorted(problem._meshdict.items()):
            self.budget.debit("coverage_calls")
            if hasattr(mesh, "get_element"):
                element = mesh.get_element()
                _, fields = element._ode_elem_to_numpy()
                values = {}
                for field, index in sorted(fields.items()):
                    data = element.internal_data_pt(index)
                    self.budget.debit("storage_values", data.ntstorage() * data.nvalue())
                    values[field] = [[data.value_at_t(t, i) for i in range(data.nvalue())]
                                     for t in range(data.ntstorage())]
                result[name] = values
            else:
                contribution = self.ms._local_contribution(mesh)
                result[name] = {key: arrays([value])[0] for key, value in contribution.items()}
        for mesh in problem._interfacemeshes:
            self.budget.debit("coverage_calls")
            result[mesh.get_full_name()] = arrays(mesh.save_elemental_state())
        return result

    def define(self, original, problem, state, **kwargs):
        if state.save:
            return original(problem, state, **kwargs)
        if self.observer is not None:
            raise Refusal("nested state reads are unsupported")
        self.mesh_names, self.mesh_end = [], 0
        start = len(self.receipts)
        observer = ReadObserver(state, self.budget)
        self.observer = observer
        try:
            result = original(problem, observer, **kwargs)
            self.last_load_receipts = self.require_bulk_receipts(problem, start)
            unique_names(self.mesh_names, problem._meshdict, "bulk/ODE mesh")
            names = [mesh.get_full_name() for mesh in problem._interfacemeshes]
            unique_names(names, names, "live interface")
            combined = [*problem._meshdict, *names]
            unique_names(combined, combined, "live mesh across storage roles")
            meshes = dict(zip(names, problem._interfacemeshes, strict=True))
            blocks = check_interface_events(observer.events[self.mesh_end:], meshes,
                                             state.version_at_least)
            self.pending = blocks
            return result
        finally:
            self.observer = None

    def require_bulk_receipts(self, problem, start):
        """Each deserialisation must intercept each current bulk mesh once."""
        expected = [name for name, mesh in problem._meshdict.items()
                    if not hasattr(mesh, "get_element")]
        current = self.receipts[start:]
        if any(not isinstance(item, dict) or item.get("encoded_record_coverage") is not True
               or not isinstance(item.get("mesh"), str) for item in current):
            raise Refusal("bulk coverage lacks a successful interception receipt")
        unique_names([item["mesh"] for item in current], expected,
                     "per-deserialisation bulk coverage")
        return copy.deepcopy(current)

    def apply(self, original, problem):
        import numpy as np

        live_names = [mesh.get_full_name() for mesh in problem._interfacemeshes]
        unique_names(live_names, list(self.pending), "rebuilt interface")
        meshes = {mesh.get_full_name(): mesh for mesh in problem._interfacemeshes}
        tracer_blocks = getattr(problem, "_pending_interface_tracers", None) or {}
        for name, mesh in meshes.items():
            keys, lens, data = self.pending[name]
            stored = keyed_blocks(keys, lens, data, 3, "interface")
            self.budget.debit("coverage_calls")
            current_data, current_lens = mesh.save_elemental_state()
            current = keyed_blocks(np.asarray(mesh.get_interface_element_structural_keys(), dtype=np.int64).reshape(-1, 3),
                                   np.asarray(current_lens, dtype=np.int64), current_data, 3, "current interface")
            if {key: value[0] for key, value in stored.items()} != {
                    key: value[0] for key, value in current.items()}:
                raise Refusal("interface missing/extra keys or block sizes")
        result = original(problem)
        for name, mesh in meshes.items():
            self.budget.debit("coverage_calls")
            data, lens = mesh.save_elemental_state()
            if keyed_blocks(np.asarray(mesh.get_interface_element_structural_keys(), dtype=np.int64).reshape(-1, 3),
                            np.asarray(lens, dtype=np.int64), data, 3,
                            "loaded interface") != keyed_blocks(*self.pending[name], 3, "interface"):
                raise Refusal("interface history was not fully applied")
            self.check_tracers(mesh, tracer_blocks.get(name, {}), True)
        self.pending = {}
        self.post_transfer_fields = self.field_fingerprint(problem)
        return result


def actual_pins(problem, *, meshstate=None):
    """Actual semantic storage locations and flags, independently of free-DOF labels."""
    import numpy as np

    if meshstate is None:
        from pyoomph.meshes import meshstate

    result = []

    def data_flags(role, data):
        result.append([role, data.nvalue(), data.ntstorage(),
                       [bool(data.is_pinned(i)) for i in range(data.nvalue())]])

    for name, mesh in sorted(problem._meshdict.items()):
        if hasattr(mesh, "get_element"):
            element = mesh.get_element()
            _, fields = element._ode_elem_to_numpy()
            for field, index in sorted(fields.items()):
                data_flags([name, "ode", field], element.internal_data_pt(index))
            continue
        keys = np.asarray(mesh.get_element_structural_keys(), dtype=np.int64).reshape(-1, 2)
        flat, stride = mesh.get_element_node_indices()
        nodes = np.asarray(flat, dtype=np.int64).reshape(len(keys), int(stride))
        node_keys = meshstate._node_keys(mesh, keys, nodes)
        for index, node in enumerate(mesh.nodes()):
            key = [int(v) for v in node_keys[index]]
            if node.ndim() != 2:
                raise Refusal("declared meridional node dimension differs")
            data_flags([name, "node", key], node)
            data_flags([name, "position", key], node.variable_position_pt())
        for key, element in zip(keys, mesh.elements(), strict=True):
            for i in range(element.ninternal_data()):
                data_flags([name, "element", [int(v) for v in key], i], element.internal_data_pt(i))
    for mesh in sorted(problem._interfacemeshes, key=lambda item: item.get_full_name()):
        keys = np.asarray(mesh.get_interface_element_structural_keys(), dtype=np.int64).reshape(-1, 3)
        for key, element in zip(keys, mesh.elements(), strict=True):
            for i in range(element.ninternal_data()):
                data_flags([mesh.get_full_name(), "interface", [int(v) for v in key], i],
                           element.internal_data_pt(i))
    return {"count": len(result), "sha256": hashlib.sha256(
        json.dumps(result, separators=(",", ":")).encode()).hexdigest()}


def declared_constraints(problem):
    """Check the model's strong port/axis constraints and coupled m=0 globals."""
    strong_slots = positions = 0
    for name in ("liquid/wall", "liquid/lower", "liquid/upper", "liquid/axis_front",
                 "liquid/axis_rear", "gas/gas_axis"):
        mesh = problem.get_mesh(name)
        for field in ("velocity_x", "velocity_phi"):
            count = 0
            for element in mesh.elements():
                for data, index in element.get_field_data_list(field, True):
                    if data is None or index < 0 or not data.is_pinned(index) or data.value(index) != 0:
                        raise Refusal("declared strong velocity constraint differs: " + name + "/" + field)
                    count += 1
            if not count:
                raise Refusal("declared strong velocity boundary is empty")
            strong_slots += count
        coordinates = (0, 1) if name in {"liquid/wall", "liquid/lower", "liquid/upper"} else (0,)
        for node in mesh.nodes():
            if any(not node.position_is_pinned(coordinate) for coordinate in coordinates):
                raise Refusal("declared fixed-boundary/axis coordinate pin differs")
            positions += len(coordinates)
    for name, field in (("globals", "U"), ("gas_volume", "pressure")):
        element = problem.get_ode(name).get_element()
        _, fields = element._ode_elem_to_numpy()
        if set(fields) != {field}:
            raise Refusal("declared global constraint storage differs")
        data = element.internal_data_pt(fields[field])
        if data.nvalue() != 1 or data.is_pinned(0):
            raise Refusal("m=0 frame or gas-volume global is incorrectly pinned")
    return {"strong_velocity_slots": strong_slots, "fixed_coordinate_slots": positions,
            "coupled_globals": ["globals/U", "gas_volume/pressure"]}


@contextmanager
def native_guards(problem_type, bulk_types, ode_type, meshstate, backend):
    """Scoped native-entry protection, also exercisable with Python-only doubles."""
    coverage, budget, denied = backend.coverage, backend.budget, []

    def deny(name):
        def call(*args, **kwargs):
            denied.append(name)
            raise Refusal("forbidden native operation: " + name)
        return call

    with ExitStack() as stack:
        for name in FORBIDDEN:
            if hasattr(problem_type, name):
                stack.enter_context(patched(problem_type, name, deny(name)))
        for name, operation in {"initialise": "initialise", "load_state": "load_state",
                "save_state": "save_state", "_snapshot_state": "snapshot",
                "get_residuals": "get_residuals", "setup_pinning": "bc_calls",
                "reapply_boundary_conditions": "bc_calls"}.items():
            original = getattr(problem_type, name)

            def counted(problem, *args, _original=original, _op=operation, **kwargs):
                budget.debit(_op)
                return _original(problem, *args, **kwargs)
            stack.enter_context(patched(problem_type, name, counted))
        original = problem_type._define_state_file
        stack.enter_context(patched(problem_type, "_define_state_file",
            lambda p, state, **kw: coverage.define(original, p, state, **kw)))
        original_apply = problem_type._apply_interface_states
        stack.enter_context(patched(problem_type, "_apply_interface_states",
            lambda p: coverage.apply(original_apply, p)))
        original_bulk = meshstate.load_mesh_state
        stack.enter_context(patched(meshstate, "load_mesh_state",
            lambda mesh, state: coverage.bulk(original_bulk, mesh, state)))
        for cls in (*bulk_types, ode_type):
            original_mesh = cls._define_state_file

            def observe(mesh, state, _original=original_mesh, **kw):
                return coverage.mesh(_original, mesh, state, **kw)
            stack.enter_context(patched(cls, "_define_state_file", observe))
            if cls is ode_type:
                continue
            for name, operation in (("unrefine_uniformly", "replay_unrefine"),
                    ("refine_selected_elements_by_index", "replay_refine")):
                method = getattr(cls, name)

                def replay(mesh, *args, _original=method, _op=operation, **kwargs):
                    if backend.mode not in {"load", "restore"}:
                        return deny(_op)(mesh, *args, **kwargs)
                    budget.debit(_op)
                    return _original(mesh, *args, **kwargs)
                stack.enter_context(patched(cls, name, replay))
        yield
        if denied:
            raise Refusal("a forbidden native route was attempted")


def runtime_fences(resources, *, read=None, affinity=None, nodename=None):
    """Observe this process's exact host, enforced CPUs and finite v2 memory cap."""
    read = (lambda path: path.read_text()) if read is None else read
    affinity = os.sched_getaffinity if affinity is None else affinity
    try:
        host = os.uname().nodename if nodename is None else nodename()
        cpus = sorted(affinity(0))
        lines = read(Path("/proc/self/cgroup")).splitlines()
    except (OSError, AttributeError) as error:
        raise Refusal("runtime resource fences are unreadable or unsupported") from error
    if host != resources["host"] or cpus != sorted(resources["cpus"]):
        raise Refusal(f"actual runtime host/affinity differs: observed host={host!r}, CPUs={cpus!r}")
    if len(lines) != 1 or not lines[0].startswith("0::/"):
        raise Refusal("own unified cgroup v2 membership is required")
    membership = lines[0][3:]
    if membership.startswith("//") or os.path.normpath(membership) != membership or "\x00" in membership:
        raise Refusal("own cgroup v2 path is not canonical")
    memory_file = Path("/sys/fs/cgroup") / membership.lstrip("/") / "memory.max"
    try:
        raw = read(memory_file).strip()
    except OSError as error:
        raise Refusal("own cgroup memory.max is unreadable") from error
    if not re.fullmatch(r"[1-9][0-9]*", raw) or int(raw) > resources["memory_bytes"]:
        raise Refusal(f"own cgroup memory.max must be finite and within the reservation: "
                      f"{memory_file}={raw!r}")
    return {"host": host, "enforced_cpus": cpus, "cgroup_v2": lines[0],
            "memory_max_file": str(memory_file), "memory_max_bytes": int(raw),
            "reservation_memory_bytes": resources["memory_bytes"],
            "enforcement": "own unified-v2 kernel memory.max and actual CPU affinity"}


class NativeBackend:
    """Exact-pin adapter using fresh Problem instances in one interpreter."""

    def preflight(self, resources):
        self.preflight_fence = runtime_fences(resources)
        return copy.deepcopy(self.preflight_fence)

    @contextmanager
    def session(self, d, output, budget):
        self.runtime_fence = runtime_fences(budget.reservation["resources"])
        if self.runtime_fence != getattr(self, "preflight_fence", None):
            raise Refusal("session runtime fences do not match the pre-claim observation")
        budget.debit("construct")
        from pyoomph.generic.mpi import get_mpi_nproc
        from pyoomph.meshes import mesh as meshes
        from pyoomph.meshes import meshstate

        from runners.extract_paper_port import _clear_completed_failure_frames, preserving_context

        if model.PYOOMPH_COMMIT != "a186e07e1a7ea6b74ecc4f3a3fc39cc763d41618":
            raise Refusal("unsupported native API pin")
        nproc = get_mpi_nproc()
        if type(nproc) is not int or nproc not in (0, 1):
            raise Refusal("reconstruction requires serial same-interpreter Problem instances; "
                          "fresh OS-process equivalence is not established")
        problem_type = model._native_problem_types()[0]
        self.coverage, self.budget, self.mode = Coverage(budget, meshstate), budget, "construct"
        with native_guards(problem_type, (meshes.MeshFromTemplate1d, meshes.MeshFromTemplate2d,
                           meshes.MeshFromTemplate3d), meshes.ODEStorageMesh, meshstate, self):
            problem = model.build_problem(d["case"], initial_bond=d["case"]["physics"]["bond"])
            with preserving_context(problem):
                try:
                    problem.set_output_directory(str(output))
                    problem.set_linear_solver("superlu")
                    problem.set_c_compiler("system")
                    problem.initial_adaption_steps = 0
                    problem.project_initial_conditions = False
                    problem.setup_for_stability_analysis(azimuthal_stability=True, analytic_hessian=False)
                    problem.initialise()
                    if problem.is_distributed():
                        raise Refusal("distributed storage coverage is unsupported")
                    yield problem
                except BaseException as error:
                    _clear_completed_failure_frames(error)
                    raise

    def load(self, problem, d, state, companions):
        start = len(self.coverage.receipts)
        self.mode = "load"
        try:
            problem.load_state(str(state), quiet=True,
                additional_info={"exchange_msh_file": companions["exchange"]})
        finally:
            self.mode = "observe"
        receipts = self.coverage.require_bulk_receipts(problem, start)
        self.verify(problem, d, companions)
        return receipts

    def verify(self, problem, d, companions):
        candidate = d["candidate"]
        template = problem._paper_mesh_template._get_template()
        if (problem.case != d["case"] or type(template).__name__ != TEMPLATE["class"]
                or template.mesh_mode != TEMPLATE["mesh_mode"]
                or problem.geometry != model.case_geometry(d["case"])
                or problem.bulk_resolution != d["case"]["mesh"]["bulk_resolution"]
                or problem.film_elements != d["case"]["mesh"]["film_elements"]
                or problem.remove_macro_elements_after_initial_adaption != "auto"
                or problem.apply_Dirichlet_BCs_by_dof_removing is not True
                or problem.automatically_remove_dofs_without_equations is not True
                or Path(template._meshfile).resolve(strict=True) != Path(companions["msh"]["path"])
                or problem.get_bifurcation_tracking_mode() != ""
                or model.stationary_layout(problem, True) != candidate["layout"]
                or problem._last_bc_setting != candidate["bc_marker"]
                or {name: float(problem.get_global_parameter(name).value) for name in ("Ca_in", "Bo")}
                    != {"Ca_in": d["case"]["physics"]["ca_in"], "Bo": d["case"]["physics"]["bond"]}
                or set(problem._meshdict) != {"liquid", "gas", "globals", "gas_volume"}
                or problem._domains_to_remesh or problem._remesh_requested_inside_solve):
            raise Refusal("live declared model, forcing, template, AZ layout, BC or pending work differs")
        for name in ("msh", "geo_unrolled"):
            shared.bound(companions[name])
        if template.remesher is not None and template.remesher.template is not template:
            raise Refusal("current remesher has foreign template ownership")
        if self.coverage.field_fingerprint(problem) != self.coverage.post_transfer_fields:
            raise Refusal("standard current-model load replaced transferred coefficients or histories")

    def signature(self, problem):
        self.budget.debit("signature_calls")
        self.budget.debit("coverage_calls")
        signature = model._stationary_state_signature(problem, True)
        signature["actual_pins"] = actual_pins(problem)
        return signature

    def compliance(self, problem):
        before = self.signature(problem)
        problem.setup_pinning()
        problem.reapply_boundary_conditions()
        if self.signature(problem) != before:
            raise Refusal("declared current-model BC/pin reapplication is not idempotent")
        self.budget.debit("coverage_calls")
        constraints = declared_constraints(problem)
        return {"current_declared_setup_and_reapplication": True,
                "actual_pins": before["actual_pins"], "constraints": constraints,
                "old_pin_equality": "UNESTABLISHED"}

    def process_record(self, problem):
        from runners import extract_paper_port as extract

        flags = (*extract.LOADED_FLAGS, "apply_Dirichlet_BCs_by_dof_removing",
                 "automatically_remove_dofs_without_equations",
                 "remove_macro_elements_after_initial_adaption", "max_refinement_level",
                 "continuation_data_in_states")
        return {"flags": {name: snapshot_value_copy(getattr(problem, name)) for name in flags
                          if hasattr(problem, name)},
                "registries": extract._registry_record(problem),
                "steppers": [{"identity": id(problem.time_stepper_pt(i)),
                              "steady": problem.time_stepper_pt(i).is_steady()}
                             for i in range(problem.ntime_stepper())],
                "unsteady_steps": problem.timestepper.get_num_unsteady_steps_done(),
                "solver_compiler_assembler": [id(value) for value in (
                    problem._lasolver, problem._eigensolver, problem.get_ccompiler(),
                    problem.get_custom_assembler())],
                "pending_domains": len(problem._domains_to_remesh),
                "pending_remesh": problem._remesh_requested_inside_solve,
                "classification": "current-process inventory; old-process equality unestablished"}

    def snapshot(self, problem):
        from runners import extract_paper_port as extract

        anchors = extract._IdentityAnchors(problem)
        try:
            before = self.signature(problem)
            flags = {name: snapshot_value_copy(getattr(problem, name)) for name in extract.LOADED_FLAGS
                     if hasattr(problem, name)}
            configuration = {name: snapshot_value_copy(getattr(problem, name)) for name in (
                "apply_Dirichlet_BCs_by_dof_removing", "automatically_remove_dofs_without_equations",
                "remove_macro_elements_after_initial_adaption", "max_refinement_level",
                "continuation_data_in_states")}
            steady = tuple(problem.time_stepper_pt(i).is_steady()
                           for i in range(problem.ntime_stepper()))
            choices = (problem._lasolver, problem._eigensolver, problem.get_ccompiler(),
                       problem.get_custom_assembler())
            setting = problem.eigen_data_in_states
            try:
                problem.eigen_data_in_states = True
                native = problem._snapshot_state()
            finally:
                problem.eigen_data_in_states = setting
            exchange = {}
            for _, _, spelling in runner._state_mesh_entries(io.BytesIO(native)):
                # Preserve the exact live relative spelling: a changed spelling
                # would create a replacement template even for identical bytes.
                exchange[spelling] = spelling
            if self.signature(problem) != before:
                raise Refusal("snapshot changed native state")
            return {"native": native, "before": before, "flags": flags, "steady": steady,
                    "configuration": configuration, "choices": choices,
                    "exchange": exchange, "anchors": anchors,
                    "process_before": self.process_record(problem)}
        except BaseException:
            anchors.release()
            raise

    def restore(self, problem, snapshot):
        self.budget.debit("restore")
        start = len(self.coverage.receipts)
        self.mode = "restore"
        try:
            problem.load_state(io.BytesIO(snapshot["native"]), quiet=True,
                additional_info={"exchange_msh_file": snapshot["exchange"]})
            self.coverage.require_bulk_receipts(problem, start)
            for name, value in snapshot["flags"].items():
                setattr(problem, name, value)
            for i, state in enumerate(snapshot["steady"]):
                stepper = problem.time_stepper_pt(i)
                stepper.make_steady() if state else stepper.undo_make_steady()
            snapshot["anchors"].verify(problem)
            if (self.signature(problem) != snapshot["before"]
                    or any(current is not original for current, original in zip(
                        (problem._lasolver, problem._eigensolver, problem.get_ccompiler(),
                         problem.get_custom_assembler()), snapshot["choices"], strict=True))
                    or problem._domains_to_remesh or problem._remesh_requested_inside_solve
                    or {name: getattr(problem, name) for name in snapshot["configuration"]}
                        != snapshot["configuration"]):
                raise Refusal("full native/current-process restoration failed")
            if {name: getattr(problem, name) for name in snapshot["flags"]} != snapshot["flags"]:
                raise Refusal("current-process Python flags failed restoration")
            snapshot["process_after"] = self.process_record(problem)
            if snapshot["process_after"] != snapshot["process_before"]:
                raise Refusal("recorded current-process inventory failed restoration")
        finally:
            self.mode = "observe"

    def release_snapshot(self, snapshot):
        snapshot["anchors"].release()
        snapshot["choices"] = ()
        snapshot["anchors"] = None

    def process_evidence(self, snapshot):
        return {key: copy.deepcopy(snapshot[key]) for key in ("process_before", "process_after")}

    def measures(self, problem, case):
        self.budget.debit("measure_calls")
        return {**corner._native_measures(problem, case), "frame_speed": problem.frame_speed()}

    def save(self, problem, path):
        if path.exists() or path.is_symlink():
            raise Refusal("new reconstructed-state output is already occupied")
        setting = problem.eigen_data_in_states
        try:
            problem.eigen_data_in_states = True
            problem.save_state(str(path), quiet=True)
        finally:
            problem.eigen_data_in_states = setting


def command_for(arguments):
    return [sys.executable, str(ROOT / DRIVER), *arguments]


def parser():
    result = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    result.add_argument("case", type=Path)
    result.add_argument("--out", required=True)
    result.add_argument("--policy", type=Path, required=True)
    result.add_argument("--policy-sha256", required=True)
    result.add_argument("--admission", type=Path)
    result.add_argument("--admission-sha256")
    mode = result.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--execute", action="store_true")
    return result


def canonical_controls(arguments):
    flags = {"--out", "--policy", "--policy-sha256", "--admission", "--admission-sha256",
             "--execute", "--check", "--help"}
    for value in arguments:
        if value.startswith("--") and value not in flags:
            raise Refusal("noncanonical control spelling: " + value)
    if any(arguments.count(flag) > 1 for flag in flags):
        raise Refusal("duplicate control spelling")


def check_command(command, d, admission_record):
    """Bind exactly the arguments consumed by main, never unrelated process argv."""
    if (not isinstance(command, list) or len(command) < 3
            or any(not isinstance(value, str) or not value for value in command)
            or command[:2] != [sys.executable, str(ROOT / DRIVER)]):
        raise Refusal("explicit consumed execution command is required")
    canonical_controls(command[2:])
    for flag in ("--out", "--policy", "--policy-sha256", "--admission", "--admission-sha256",
                 "--execute"):
        if command[2:].count(flag) != 1:
            raise Refusal("execution command has missing or repeated controls")
    try:
        args = parser().parse_args(command[2:])
    except SystemExit as error:
        raise Refusal("execution command is invalid") from error
    if (args.check or not args.execute or str(args.case) != d["policy"]["case"]["path"]
            or str(output_path(args.out)) != d["policy"]["output"]
            or {"path": str(args.policy), "sha256": args.policy_sha256} != d["policy_record"]
            or {"path": str(args.admission), "sha256": args.admission_sha256} != admission_record):
        raise Refusal("consumed command differs from case, policy, admission or output")


def copy_inputs(d, directory):
    """Stage both curved companions under a common basename; never rewrite input bytes."""
    candidate = d["candidate"]
    directory.mkdir(mode=0o700)
    result = {}
    values = {"state": candidate["state"], "msh": candidate["companions"]["msh"],
              "geo_unrolled": candidate["companions"]["geo_unrolled"]}
    for role, value in values.items():
        source = shared.bound(value)
        name = {"state": "state.dump", "msh": "template.msh",
                "geo_unrolled": "template.geo_unrolled"}[role]
        destination = directory / name
        fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(source.read_bytes())
            stream.flush()
            os.fsync(stream.fileno())
        shared.bound({"path": str(destination), "sha256": value["sha256"]})
        shared.bound(value)
        result[role] = record(destination)
    result["exchange"] = {candidate["companions"]["stored_path"]: result["msh"]["path"]}
    return result


def raw_checks(values, case):
    checked = corner.qualification_measures(values, case)
    area = corner._finite(values, "lower_port_area", positive=True)
    squared = corner._finite(values, "lower_pressure_squared_integral", nonnegative=True)
    if values["lower_pressure_rms"] != math.sqrt(squared / area):
        raise Refusal("full outlet RMS does not match raw full-port integrals")
    return checked


def validate_current_signature(value, d):
    """Reject incomplete equality witnesses, even when both sides are empty."""
    if not isinstance(value, dict):
        raise Refusal("current signature is not an object")
    arrays = value.get("arrays")
    fields = {"free_dofs", "positional_dof_mask", "pinned_values_with_positions",
              "interface_z", "interface_r"}
    if not isinstance(arrays, dict) or set(arrays) != fields:
        raise Refusal("current fields/pinned values/profile fingerprints are incomplete")
    for item in arrays.values():
        if (not isinstance(item, dict) or not sha(item.get("sha256"))
                or not isinstance(item.get("shape"), list) or not item["shape"]
                or any(type(size) is not int or size < 0 for size in item["shape"])
                or not isinstance(item.get("dtype"), str) or not item["dtype"]):
            raise Refusal("current array fingerprint is malformed")
    serialized, pins = value.get("serialized_state", {}), value.get("actual_pins", {})
    if (value.get("layout") != d["candidate"]["layout"]
            or value.get("parameters") != {"Ca_in": d["case"]["physics"]["ca_in"],
                                          "Bo": d["case"]["physics"]["bond"]}
            or value.get("bc_cache_marker") != d["candidate"]["bc_marker"]
            or serialized.get("bc_cache_marker") != value.get("bc_cache_marker")
            or not sha(serialized.get("sha256")) or not sha(serialized.get("payload_sha256"))
            or not sha(pins.get("sha256")) or type(pins.get("count")) is not int
            or pins["count"] <= 0):
        raise Refusal("current layout, forcing, literal BC, histories or actual pin flags differ")
    for name in ("time", "volume", "frame_speed"):
        corner._finite(value, name, positive=name == "volume")


def _renameat2_api():
    """Linux stdio.h renameat2 and RENAME_NOREPLACE; unavailable means refusal."""
    if sys.platform != "linux":
        raise Refusal("atomic no-overwrite publication requires Linux renameat2")
    import ctypes

    try:
        function = ctypes.CDLL(None, use_errno=True).renameat2
    except (AttributeError, OSError) as error:
        raise Refusal("atomic no-overwrite renameat2 is unavailable") from error
    function.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    function.restype = ctypes.c_int
    return function


def require_atomic_publication():
    import ctypes

    function = _renameat2_api()
    ctypes.set_errno(0)
    # Invalid descriptors and relative names cannot publish a file. EBADF
    # confirms that the kernel recognises this syscall and NOREPLACE flag.
    result = function(-1, b"atomic-publication-probe", -1, b"atomic-publication-probe", 1)
    if result != -1 or ctypes.get_errno() != errno.EBADF:
        raise Refusal("kernel atomic no-overwrite publication availability is unproved")
    return {"method": "Linux renameat2(RENAME_NOREPLACE)", "no_overwrite": True}


def atomic_publish(directory_fd, temporary, final):
    import ctypes

    function = _renameat2_api()
    if function(directory_fd, os.fsencode(temporary), directory_fd, os.fsencode(final), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), final)


class DirectoryCustody:
    """Publish through an owned directory descriptor, never a replacement path."""

    def __init__(self, path, descriptor):
        self.path, self.fd = path, descriptor
        self.identity = self.stat_identity(os.fstat(descriptor))
        self.publications = {}
        if self.identity["uid"] != os.geteuid() or not stat.S_ISDIR(self.identity["mode"]):
            raise Refusal("publication directory is not owned by this user")

    @staticmethod
    def stat_identity(value):
        return {"device": value.st_dev, "inode": value.st_ino,
                "uid": value.st_uid, "mode": value.st_mode}

    @classmethod
    def open(cls, path, expected):
        shared.canonical(str(path), directory=True)
        descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            result = cls(path, descriptor)
            if result.identity != expected:
                raise Refusal("bound attempt directory identity changed")
            result.verify()
            return result
        except BaseException:
            os.close(descriptor)
            raise

    def verify(self, *, named=True):
        if self.stat_identity(os.fstat(self.fd)) != self.identity:
            raise Refusal("retained publication directory identity changed")
        if named:
            shared.canonical(str(self.path), directory=True)
            if self.stat_identity(self.path.stat(follow_symlinks=False)) != self.identity:
                raise Refusal("publication path was replaced")

    def exclusive(self, name, payload, *, named=True, not_after_utc=None, state_record=None,
                  bound_records=(), jsonl=False):
        self.verify(named=named)
        if not isinstance(name, str) or not name or Path(name).name != name or name in {".", ".."}:
            raise Refusal("publication name must be one literal filename")
        raw = (json.dumps(payload, sort_keys=True, indent=None if jsonl else 2,
                          allow_nan=False) + "\n").encode()
        self.verify(named=named)
        temporary = "." + name + ".pending"
        status = {"temporary": temporary, "temporary_complete": False,
                  "publication_attempted": False, "published": False,
                  "directory_fsync_completed": False, "identity_verified_after": False}
        self.publications[name] = status
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=self.fd)
        with os.fdopen(descriptor, "wb") as stream:
            if stream.write(raw) != len(raw):
                raise OSError("short temporary publication write")
            stream.flush()
            os.fsync(stream.fileno())
        status["temporary_complete"] = True
        if state_record is not None:
            shared.bound(state_record)
        for value in bound_records:
            shared.bound(value)
        if not_after_utc is not None:
            shared.check_time(not_after_utc)
        self.verify(named=named)
        status.update(publication_attempted=True, published=None)
        try:
            atomic_publish(self.fd, temporary, name)
        except OSError as error:
            if error.errno == errno.EEXIST:
                status["published"] = False
            raise
        status["published"] = True
        os.fsync(self.fd)
        status["directory_fsync_completed"] = True
        self.verify(named=named)
        status["identity_verified_after"] = True

    def close(self):
        os.close(self.fd)


def claim_output(output, identity, manifest, parent):
    """Return custody only after the exclusive manifest claim succeeds."""
    parent.verify()
    if parent.identity != identity["parent"] or output.parent != parent.path:
        raise Refusal("output claim has a foreign parent")
    if identity["mode"] == "absent":
        os.mkdir(output.name, mode=0o700, dir_fd=parent.fd)
    descriptor = os.open(output.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                         dir_fd=parent.fd)
    custody = None
    try:
        custody = DirectoryCustody(output, descriptor)
        current = os.fstat(descriptor)
        if identity["mode"] == "precreated_empty":
            expected = {**custody.identity, "mtime_ns": current.st_mtime_ns,
                        "ctime_ns": current.st_ctime_ns}
            if expected != identity["directory"]:
                raise Refusal("precreated output identity changed before claim")
        custody.verify()
        if os.listdir(descriptor):
            raise Refusal("output is occupied at the exclusive claim")
        custody.exclusive("run-manifest.json", manifest)
        if os.listdir(descriptor) != ["run-manifest.json"]:
            raise Refusal("output gained foreign entries during claim")
        parent.verify()
        custody.verify()
        return custody
    except BaseException as error:
        if custody is not None:
            error.add_note("output-claim publication status: " + json.dumps(custody.publications))
        os.close(descriptor)
        raise


def diagnostic_value(value):
    """Keep failed observations legible even when their strict JSON is invalid."""
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite": repr(value)}
    if isinstance(value, dict):
        return {str(key): diagnostic_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [diagnostic_value(item) for item in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return {"unserializable_type": type(value).__name__, "representation": repr(value)}


def execute(declaration, admission_record, *, command, backend=None):
    """Restore separate warm/cold Problem instances in this same interpreter."""
    d = prepare(declaration["policy_record"])
    if d != declaration:
        raise Refusal("prepared declaration changed")
    check_command(command, d, admission_record)
    admission, reservation = admission_for(admission_record, d)
    backend = NativeBackend() if backend is None else backend
    preflight = backend.preflight(reservation["resources"])
    publication_api = require_atomic_publication()
    output, candidate = output_path(d["policy"]["output"]), d["candidate"]
    # These are fresh binary checks, deliberately outside metadata preparation.
    for value in (candidate["state"], candidate["companions"]["msh"],
                  candidate["companions"]["geo_unrolled"]):
        shared.bound(value)
    original_state = Path(candidate["state"]["path"])
    if (runner.state_mesh_references(original_state) != [candidate["companions"]["stored_path"]]
            or runner.state_bc_cache_marker(original_state) != candidate["bc_marker"]):
        raise Refusal("raw state template references or literal BC marker differ")
    inventory = final.tree_inventory(candidate["parent_root"])
    manifest = {"schema": "pyoomph-runner-manifest-v1", "created_at": datetime.now(UTC).isoformat(),
        "case_file": d["policy"]["case"]["path"], "case_path": d["policy"]["case"]["path"],
        "case_sha256": d["policy"]["case"]["sha256"], "case_id": d["case"]["case_id"],
        "case_fields_used": model.CASE_FIELDS_USED, "units": "nondimensional (sigma=mu_liquid=R0=1)",
        "nondimensionalization": d["case"]["nondimensionalization"], "argv": command,
        "runner": {"path": str(ROOT / DRIVER), "sha256": d["policy"]["driver_sha256"]},
        "runner_path": str(ROOT / DRIVER), "runner_sha256": d["policy"]["driver_sha256"],
        "component_commit": d["component"]["commit"], "component": d["component"],
        "pyoomph": d["environment"], "azimuthal_stability": True,
        "reconstruction_policy": d["policy_record"], "candidate": candidate,
        "kind": KIND, "nonclaims": NONCLAIMS, "process_scope": PROCESS_SCOPE,
        "preflight_runtime_fence": preflight, "publication_api": publication_api}
    json.dumps(manifest, allow_nan=False)
    budget = Budget(d, admission_record, admission, reservation)
    results, observations, owned, saved_state, claimed = [], [], None, None, None
    parent = DirectoryCustody.open(output.parent, d["policy"]["output_identity"]["parent"])
    try:
        budget.claim_once()
        claimed = claim_output(output, d["policy"]["output_identity"], manifest, parent)
        publication_deadline = min((d["policy"]["not_after_utc"], admission["not_after_utc"],
                                    reservation["not_after_utc"]), key=datetime.fromisoformat)
        # This is an execution-entry witness, not numerical progress or acceptance.
        claimed.exclusive("progress.jsonl", {
            "schema": SCHEMA + "/progress", "event": "start", "kind": KIND,
            "timestamp": datetime.now(UTC).isoformat(),
            "stage": "owned_output_claimed_before_input_staging",
            "action_id": d["policy"]["action_id"], "candidate_id": d["policy"]["candidate_id"],
            "policy": d["policy_record"], "attempt": d["policy"]["attempt"],
            "case": d["policy"]["case"], "case_id": d["case"]["case_id"],
            "admission": admission_record, "source": {key: d["policy"][key] for key in SOURCE_KEYS},
            "source_inputs": {"state": candidate["state"], "msh": candidate["companions"]["msh"],
                              "geo_unrolled": candidate["companions"]["geo_unrolled"]},
            "native_qualified": False, "ordinary_parent_eligible": False,
        }, jsonl=True, not_after_utc=publication_deadline)
        startup = {"record": record(output / "progress.jsonl"),
                   "publication_receipt": copy.deepcopy(claimed.publications["progress.jsonl"])}
        owned = copy_inputs(d, output / "owned-inputs")
        for index, role in enumerate(("warm", "cold")):
            if final.tree_inventory(candidate["parent_root"]) != inventory:
                raise Refusal("original parent changed before reconstruction")
            state = Path(owned["state"]["path"]) if index == 0 else output / "reconstructed.dump"
            companions = copy.deepcopy(owned)
            if index:
                shared.bound(saved_state)
                references = runner.state_mesh_references(state)
                if (len(references) != 1 or (state.parent / references[0]).resolve(strict=True)
                        != Path(owned["msh"]["path"])):
                    raise Refusal("new current stream references a foreign template")
                companions["exchange"] = {references[0]: owned["msh"]["path"]}
            with backend.session(d, output / (role + "-solver"), budget) as problem:
                if backend.runtime_fence != preflight:
                    raise Refusal("session runtime fences changed after preflight")
                if index:
                    shared.bound(saved_state)
                for value in (owned["state"], owned["msh"], owned["geo_unrolled"]):
                    shared.bound(value)
                coverage = backend.load(problem, d, state, companions)
                compliance = backend.compliance(problem)
                baseline = backend.signature(problem)
                validate_current_signature(baseline, d)
                snapshot, primary = backend.snapshot(problem), None
                restored = False
                try:
                    values = backend.measures(problem, d["case"])
                    observations.append({"role": role, "raw_measurements": copy.deepcopy(values)})
                    checks = raw_checks(values, d["case"])
                    if backend.signature(problem) != baseline:
                        raise Refusal("measurement changed complete current state")
                    if index == 0:
                        backend.save(problem, output / "reconstructed.dump")
                        claimed.verify()
                        saved_path = shared.canonical(str(output / "reconstructed.dump"))
                        saved_state = record(saved_path)
                except BaseException as error:  # noqa: BLE001 - restore while preserving interrupts.
                    primary = error
                finally:
                    try:
                        if isinstance(primary, (KeyboardInterrupt, SystemExit)):
                            primary.add_note("native restoration skipped after interrupt")
                        else:
                            backend.restore(problem, snapshot)
                            restored = backend.signature(problem) == baseline
                            if not restored:
                                raise Refusal("restored complete state differs")
                    except BaseException as error:  # noqa: BLE001 - retain the primary failure.
                        if primary is None:
                            primary = error
                        else:
                            primary.add_note("restoration failed: " + repr(error))
                    finally:
                        backend.release_snapshot(snapshot)
                if primary is not None:
                    raise primary
                results.append({"role": role, "state": baseline, "measurements": values,
                    "checks": checks, "coverage": coverage, "compliance": compliance,
                    "current_process": backend.process_evidence(snapshot),
                    "runtime_fence": copy.deepcopy(backend.runtime_fence),
                    "full_current_process_restored": restored})
        if results[0]["state"] != results[1]["state"] or results[0]["measurements"] != results[1]["measurements"]:
            raise Refusal("independent cold reconstruction differs")
        if final.tree_inventory(candidate["parent_root"]) != inventory:
            raise Refusal("immutable original parent custody failed")
        source_contract(d["policy"], runner.component_revision(ROOT), runner.pyoomph_revision())
        read_bound(d["policy_record"])
        read_bound(d["policy"]["catalog"])
        admission_for(admission_record, d)
        for value in (d["policy"]["case"], d["policy"]["attempt"], candidate["packet"],
                      candidate["manifest"], candidate["state"],
                      candidate["companions"]["msh"], candidate["companions"]["geo_unrolled"],
                      saved_state, owned["state"], owned["msh"], owned["geo_unrolled"], startup["record"]):
            shared.bound(value)
        result = {"schema": SCHEMA + "/result", "kind": KIND, "native_qualified": True,
            "policy": d["policy_record"], "admission": admission_record, "candidate": candidate,
            "current_source": d["component"], "current_environment": d["environment"],
            "state": saved_state, "companions": owned,
            "startup": startup,
            "parent_inventory": inventory, "checks": results, "lifecycle_debits": budget.used,
            "spent_claim": budget.claim, "ledger": record(budget.ledger),
            "prior_expenditure": reservation["prior_expenditure"],
            "historical_totals": reservation["historical_totals"], "refunds": False,
            "nonclaims": NONCLAIMS, "ordinary_parent_eligible": False, "process_scope": PROCESS_SCOPE,
            "artifact_status": "candidate_pending_successful_return_and_process_exit",
            "publication_semantics": "Atomic final name is a candidate result; successful return/exit "
                "and durability/custody receipts are required. A later failure may leave a published "
                "candidate with uncertain durability or identity; native_qualified alone is insufficient."}
        shared.check_time(d["policy"]["not_after_utc"])
        claimed.exclusive("stationary-reconstruction.json", result,
                          not_after_utc=publication_deadline, state_record=saved_state,
                          bound_records=(owned["state"], owned["msh"], owned["geo_unrolled"], startup["record"]))
        result["publication_receipt"] = copy.deepcopy(claimed.publications["stationary-reconstruction.json"])
        return result
    except BaseException as failure:
        if not budget.claim_created:
            raise

        def diagnostics(error):
            return diagnostic_value({"schema": SCHEMA + "/failure", "kind": KIND,
                "native_qualified": False, "error": repr(error),
                "notes": getattr(error, "__notes__", []), "lifecycle_debits": budget.used,
                "spent_claim": budget.claim, "completed_checks": results,
                "observations": observations, "output_claimed": claimed is not None,
                "runtime_fence": getattr(backend, "runtime_fence", None),
                "output_publications": copy.deepcopy(claimed.publications) if claimed is not None else {},
                "refunds": False, "process_scope": PROCESS_SCOPE})

        published = False
        if claimed is not None:
            try:
                claimed.exclusive("reconstruction-failure.json", diagnostics(failure))
                published = True
            except (OSError, ValueError, TypeError) as cleanup:
                failure.add_note("owned output failure publication refused: " + repr(cleanup))
        if not published:
            try:
                # The retained descriptor still names the original bound
                # attempt directory, even if its pathname was replaced.
                parent.exclusive(budget.path.stem + ".failure.json", diagnostics(failure), named=False)
            except (OSError, ValueError, TypeError) as cleanup:
                failure.add_note("spent-claim-side failure receipt unavailable: " + repr(cleanup))
        raise
    finally:
        if claimed is not None:
            claimed.close()
        parent.close()


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        canonical_controls(arguments)
        options = parser().parse_args(arguments)
        cli_output = output_path(options.out)
        policy_record = {"path": str(options.policy), "sha256": options.policy_sha256}
        d = prepare(policy_record)
        if str(options.case) != d["policy"]["case"]["path"] or str(cli_output) != d["policy"]["output"]:
            raise Refusal("CLI case or output differs from consumed policy")
        if options.check:
            if options.admission is not None or options.admission_sha256 is not None:
                raise Refusal("metadata checking grants no execution admission")
            print(json.dumps({"metadata_checked": True, "binary_integrity_verified": False,
                              "native_admission": False, "native_qualified": False}))
            return 0
        admission = {"path": str(options.admission), "sha256": options.admission_sha256}
        result = execute(d, admission, command=command_for(arguments))
        print(json.dumps({"kind": result["kind"], "native_qualified": result["native_qualified"],
                          "publication_receipt": result.get("publication_receipt"),
                          "acceptance_requires_process_exit_zero": True}))
        return 0
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
