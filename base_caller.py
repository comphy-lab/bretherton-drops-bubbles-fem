"""PRIVATE M25 source candidate. No authority, adoption, numerical or native PASS.

Only the stdlib is imported here. ROOT supplies the external authenticator by
object reference; a JSON field can neither select it nor replace its judgement.
All target imports occur inside import_pinned_sources AFTER authenticate().
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import os
import re
import signal
import stat
import sys
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

# Prospective M25 overlay: reject a hanging mismatch before the variable return.
# Its exact-batch adoption is required independently of the older A acceptance.
A_HASH = "f3c8ef123dcc479c29a4e4e37ea39bcbc6923d6130f707dd46f4db1e881b8de1"
M_HASH = "004cbe7721d36545751ed687df3d99ba69ac5c2e0222b24408ea0aeb661d7604"
G_HASH = "501dc7217c6eef88606a0e16432ded1f91d45169ec4054d34098c7e3e0bf1c25"
MODEL = "060a6e1af5889a979de9fba82fe82f7ffb9e12ad"
DEPENDENCY = "a186e07e1a7ea6b74ecc4f3a3fc39cc763d41618"
CORE = "820b3a5d53007d436655c18ceec16634285ba806d8778bb6dc4b09703456e377"
A_NAME = "_stone_m25_accepted_interface_base"
M_NAME = "runners.paper_current_m1_spectrum"
Q_NAME = "runners.paper_stationary_reconstruction"
E_NAME = "runners.extract_paper_port"
PINS = {
    A_NAME: A_HASH, M_NAME: M_HASH,
    Q_NAME: "6326b62ae9751f6a70ec00e63cb86a4078dc1378f63b4fed0c3d21b80d337023",
    E_NAME: "d5aef3b72dfa8253355ff5377848d0a8da93f9c1026f6c7270dde20fb1b92877",
    "runners.paper_current_m0_spectrum": "c8b44769d9e941e7ad4490d9967d4fb235aa8262864c70d3ed31d07fa0cb3519",
    "runners.paper_m1_fixed_two_pass": "c107f04ea3d8114fb187c926e1b3cc98e0604fbd8fedbbd30c0ac0f47ca59136",
    "runners.run_paper_case": "60448ae93c6560bd21e2a35cf00c0051cf73d7b20172748c70446c60549b6393",
    "problems.paper_bubble": "2fc3f97d45e4c4079979c663ee4d36b21088b7b13f6b8fa5b4417580f89b68ee",
    "problems.bretherton_bubble": "8d0ef915bc26a5aaff2397853bf5d1ff40718e1f41d5db13c42480bcc2568fce",
    "pyoomph.solvers.spectra": "fc758a5c6c20269dc34fe60b5203b5e441a4fe69932992b6b1f0e9cdb457a29c",
}
API_KEYS = ("metadata", "getters", "return_items", "records", "values", "bytes")
API_STOP = dict(zip(API_KEYS, (200000000, 4000000, 16000000, 40000000, 400000000, 8589934592)))
LIMIT_STOP = dict(paths=64, elements=16384, nodes=65536, mesh_nodes=500000,
                  fields=32, masters=8, nvalue=64, depth=8, string_bytes=4096)
Q_KEYS = frozenset(("construct", "initialise", "load_state", "save_state", "snapshot", "restore",
    "get_residuals", "measure_calls", "signature_calls", "bc_calls", "coverage_calls", "replay_unrefine",
    "replay_refine", "stream_records", "storage_values", "array_decode_calls", "encoded_array_bytes",
    "decode_buffer_allowance_bytes", "decoded_array_bytes"))
FIXED_KEYS = frozenset(("op_applications", "linear_solves", "sparse_actions", "correction_passes",
    "residual_evaluations", "wide_coefficient_promotions", "matrix_copy_values", "matrix_storage_bytes",
    "vector_storage_bytes", "transform_values", "precision_contract_checks", "nnz_values_visited",
    "auxiliary_checks", "auxiliary_matvecs"))
M_KEYS = frozenset(("eigensolve", "eigen_prepare", "matrix_assembly", "factorization", "matrix_values",
    "eigenvector_values", "matvec", "output_bytes", "map_getter_calls", "map_bytes"))
HELPER_KEYS = Q_KEYS | FIXED_KEYS | M_KEYS
FORBIDDEN_KEYS = FIXED_KEYS | M_KEYS | {"get_residuals", "measure_calls"}
LANES = ("work", "cleanup", "custody", "control")
HIDDEN_KEYS = ("getter_entries", "scan_steps", "scalar_visits", "allocation_traffic_bytes",
    "returned_storage_bytes", "read_bytes", "write_bytes", "compiler_invocations", "generated_bytes",
    "numbering_entries", "registry_visits", "snapshot_return_bytes", "volume_integrations",
    "frame_reads", "polyline_walks", "layout_walks", "pin_walks", "process_walks", "release_calls",
    "release_note_attempts", "context_exits", "buffer_allocations")
CHILD_OPS = {
    "input_preflight": "work", "import_scope": "work", "backend_preflight": "work",
    "session_enter": "work", "load": "work", "snapshot": "work", "pre": "work",
    "capture": "work", "post": "work", "detach": "work", "snapshot_release": "cleanup",
    "restore": "cleanup", "frame_release": "cleanup", "session_exit": "cleanup",
    "source_exit": "cleanup", "stage_candidate": "custody", "child_receipt": "custody",
}
# External ROOT manual closeout consumes these separately prepaid operations
# using the launcher's existing wait4 record; it never reaps the child again.
ROOT_CLOSEOUT_OPS = {"root_wait_record": "control", "root_reconcile": "custody", "root_publish": "custody",
    "root_archive": "custody", "root_verify": "custody", "root_checkpoint": "control", "root_ACK": "control"}
ALL_OPS = CHILD_OPS | ROOT_CLOSEOUT_OPS
ROLES = ("capability", "source", "state", "map", "time_frame", "alias_return", "c1_periodic",
         "enforcement", "whole_funding", "custody", "source_adoption")
# A fixed fallback is allocated before the native graph and never formats errors.
FALLBACK = b'{"schema":"stone-M25-refusal/v1","status":"STOP","completion":"UNKNOWN","native_PASS":false}\n'


class Stop(RuntimeError):
    """A missing or exhausted bound precondition; no retry is authorised."""


class CallNotForwarded(Stop):
    """Trusted transport refusal before the authority consumed the RPC index."""


class ReturnedResource:
    """Preallocated ownership sink, independent of completion-journal success."""
    __slots__ = ("value", "returned")

    def __init__(self):
        self.value, self.returned = None, False


def require(ok, message):
    if not ok:
        raise Stop(message)


def exact(value, keys, label):
    require(type(value) is dict and set(value) == set(keys), label + " keyset")
    return value


def uint(value, label, maximum=(1 << 63) - 1):
    require(type(value) is int and 0 <= value <= maximum, label)
    return value


def sha(value):
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def path_text(value):
    require(type(value) is str and value.startswith("/") and "\0" not in value, "absolute path required")
    require(value == os.path.normpath(value) and not value.startswith("//"), "literal canonical path required")
    return value


def tree_check(obj, *, tokens=2000000, string_bytes=4096, depth=63):
    """Bound BEFORE encoding: exact builtins only, finite scalars, no iterators."""
    active, count = set(), 0
    def visit(x, level):
        nonlocal count
        count += 1
        require(count <= tokens and level <= depth, "metadata tree ceiling")
        if type(x) in (dict, list):
            require(id(x) not in active and len(x) <= tokens - count, "metadata cycle/shape")
            active.add(id(x))
            if type(x) is dict:
                for key, value in x.items():
                    require(type(key) is str, "metadata key type")
                    visit(key, level + 1)
                    visit(value, level + 1)
            else:
                for value in x:
                    visit(value, level + 1)
            active.remove(id(x))
        elif type(x) is str:
            require(len(x) <= string_bytes and len(x.encode("utf8")) <= string_bytes, "metadata string ceiling")
        elif type(x) is int:
            require(-(1 << 63) <= x < (1 << 63), "metadata integer bound")
        elif type(x) is float:
            require(math.isfinite(x), "metadata finite float")
        else:
            require(x is None or type(x) is bool, "metadata exact JSON builtin required")
    visit(obj, 0)
    return count


def chunks(obj, pretty=False):
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=True, allow_nan=False,
        **({"indent": 2} if pretty else {"separators": (",", ":")}))
    for piece in encoder.iterencode(obj):
        yield piece.encode("ascii")
    if pretty:
        yield b"\n"


def encoding(obj, *, pretty=False, max_bytes=67108864, tokens=2000000):
    tree_check(obj, tokens=tokens)
    digest, size = hashlib.sha256(), 0
    for piece in chunks(obj, pretty):
        size += len(piece)
        require(size <= max_bytes, "pre-encoding byte ceiling")
        digest.update(piece)
    return {"bytes": size, "sha256": digest.hexdigest()}


def digest(obj):
    return encoding(obj)["sha256"]


def stationary_identity(signature):
    """Keep qualified fields/history and content-normalised mesh identity.

    Q's full signature also carries the raw snapshot hash, whose header keeps
    the literal mesh spelling. That spelling can differ between a qualified
    recorded snapshot and its retained dump. The input dump stays hash-bound;
    within-process capture and restoration still compare full signatures.
    """
    require(type(signature) is dict, "stationary signature object")
    serialized = exact(signature.get("serialized_state"),
        ("bc_cache_marker", "sha256", "payload_sha256"), "serialized stationary signature")
    require(sha(serialized["sha256"]) and sha(serialized["payload_sha256"]),
            "stationary snapshot hashes")
    return {**signature, "serialized_state": {
        "bc_cache_marker": serialized["bc_cache_marker"],
        "payload_sha256": serialized["payload_sha256"]}}


def prepared_identity(signature):
    """Bounded JSON projection of tuple-bearing, getter-only M signatures."""
    active, tokens = set(), 0

    def project(value, depth):
        nonlocal tokens
        tokens += 1
        require(tokens <= 2000000 and depth <= 63, "prepared signature shape ceiling")
        if type(value) in (dict, list, tuple):
            require(id(value) not in active and len(value) <= 2000000 - tokens,
                    "prepared signature cycle/shape")
            active.add(id(value))
            if type(value) is dict:
                result = {project(key, depth + 1): project(item, depth + 1)
                          for key, item in value.items()}
            else:
                result = [project(item, depth + 1) for item in value]
            active.remove(id(value))
            return result
        return value

    result = project(signature, 0)
    tree_check(result)
    return result


def prepared_digest(signature):
    return digest(prepared_identity(signature))


def parse_json(raw, maximum=1048576, tokens=2000000):
    require(type(raw) is bytes and len(raw) <= maximum, "bounded JSON bytes required")
    # Bound parser nesting before json.loads can allocate recursive containers.
    level, quoted, escaped = 0, False, False
    for byte in raw:
        if quoted:
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                quoted = False
        elif byte == 34:
            quoted = True
        elif byte in (91, 123):
            level += 1
            require(level <= 63, "JSON lexical depth")
        elif byte in (93, 125):
            level -= 1
            require(level >= 0, "JSON lexical balance")
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key")
            result[key] = value
        return result
    def constant(_):
        raise Stop("nonfinite JSON constant")
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    tree_check(value, tokens=tokens)
    return value


def no_nulls(value):
    if type(value) is dict:
        for item in value.values():
            no_nulls(item)
    elif type(value) is list:
        for item in value:
            no_nulls(item)
    else:
        require(value is not None, "NULL runtime binding: STOP before target import/input access")


@dataclass(frozen=True)
class RootCall:
    """Only an explicitly passed trusted callable consumes these requests."""
    stage: str
    packet_sha256: str
    subject_sha256: str
    sequence: int
    subject: object


@dataclass(frozen=True)
class RootReply:
    """Verified output of the EXTERNAL authenticator, never decoded from JSON.

    receipt_sha256 identifies ROOT's actual verification/action receipt. ROOT
    must reject invalid capabilities and stale/misbound evidence, and perform the
    whole atomic claim at claim.whole. No implementation of that trust root is
    present in this capsule; there is deliberately no success stub.
    """
    stage: str
    packet_sha256: str
    subject_sha256: str
    sequence: int
    authority_id: str
    receipt_sha256: str


class RootGateway:
    def __init__(self, authenticator, capability, raw):
        require(callable(authenticator) and capability is not None, "external ROOT authenticator/capability absent")
        require(type(raw) is bytes and len(raw) <= 1048576, "request byte ceiling")
        self.authenticator, self.capability = authenticator, capability
        self.packet_sha256 = hashlib.sha256(raw).hexdigest()
        self.sequence, self.authority_id, self.receipts = 0, None, {}
        # Authentication precedes parsing, clocks, paths, inputs, imports and resources.
        self.call("bootstrap.authenticate", raw)

    def call(self, stage, subject):
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        primary = None
        try:
            return self._consume_call(stage, subject)
        except BaseException as error:
            primary = error
            raise
        finally:
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            except BaseException:
                if primary is None:
                    raise

    def _consume_call(self, stage, subject):
        bound = hashlib.sha256(subject).hexdigest() if type(subject) is bytes else digest(subject)
        self.sequence += 1
        call = RootCall(stage, self.packet_sha256, bound, self.sequence, subject)
        try:
            result = self.authenticator(self.capability, call)
        except CallNotForwarded:
            # RPC indices are not spending units. A refused transport attempt is
            # still charged by its owner; the authority has not consumed this index.
            self.sequence -= 1
            raise
        require(type(result) is RootReply and result.stage == stage
            and result.packet_sha256 == call.packet_sha256 and result.subject_sha256 == bound
            and result.sequence == call.sequence and sha(result.receipt_sha256)
            and type(result.authority_id) is str and 1 <= len(result.authority_id) <= 128,
            "invalid external ROOT reply")
        if self.authority_id is None:
            self.authority_id = result.authority_id
        require(result.authority_id == self.authority_id, "ROOT authority identity changed")
        self.receipts[stage] = result.receipt_sha256
        return result


@dataclass(frozen=True)
class Clocks:
    activation_utc_ns: int
    activation_monotonic_ns: int
    work_stop_utc_ns: int
    native_hard_stop_utc_ns: int
    custody_stop_utc_ns: int
    control_stop_utc_ns: int
    max_drift_ns: int

    @classmethod
    def bind(cls, data, lane="work"):
        exact(data, cls.__dataclass_fields__, "immutable clocks")
        for key, value in data.items():
            uint(value, "clock " + key)
        require(0 < data["max_drift_ns"] <= 1000000000, "clock drift bound")
        base = data["activation_utc_ns"]
        for key, offset in (("work_stop_utc_ns", 900), ("native_hard_stop_utc_ns", 1200),
                            ("custody_stop_utc_ns", 1800), ("control_stop_utc_ns", 2400)):
            require(data[key] == base + offset * 1000000000, "clock reset/extension refused")
        result = cls(**data)
        result.check(lane)
        return result

    def check(self, lane):
        require(lane in LANES, "clock lane")
        utc, mono = time.time_ns(), time.monotonic_ns()
        elapsed = mono - self.activation_monotonic_ns
        require(elapsed >= 0 and abs((utc - self.activation_utc_ns) - elapsed) <= self.max_drift_ns,
                "immutable clock correlation changed")
        stop = {"work": self.work_stop_utc_ns, "cleanup": self.native_hard_stop_utc_ns,
                "custody": self.custody_stop_utc_ns, "control": self.control_stop_utc_ns}[lane]
        require(utc < stop and elapsed < stop - self.activation_utc_ns, "phase absolute STOP reached")


def freeze(value):
    if type(value) is dict:
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if type(value) is list:
        return tuple(freeze(item) for item in value)
    return value


def secure_open(path, flags=os.O_RDONLY, mode=0o600):
    """Walk absolute components using retained no-follow directory descriptors."""
    parts = path_text(path).split("/")[1:]
    require(parts and all(part not in ("", ".", "..") for part in parts), "path components")
    directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in parts[:-1]:
            following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
            os.close(directory)
            directory = following
        return os.open(parts[-1], flags | os.O_NOFOLLOW | os.O_CLOEXEC, mode, dir_fd=directory)
    finally:
        os.close(directory)


def identity(info):
    return [info.st_dev, info.st_ino, info.st_uid, stat.S_IMODE(info.st_mode)]


def read_record(record, *, retain=False):
    exact(record, ("path", "sha256", "bytes"), "artifact")
    require(sha(record["sha256"]), "artifact hash")
    size = uint(record["bytes"], "artifact byte bound")
    fd = secure_open(record["path"])
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and before.st_size == size, "artifact regular/exact size")
        hasher, total, pieces = hashlib.sha256(), 0, []
        while True:
            piece = os.read(fd, min(1048576, size + 1 - total))
            if not piece:
                break
            total += len(piece)
            require(total <= size, "artifact grew")
            hasher.update(piece)
            if retain:
                pieces.append(piece)
        after = os.fstat(fd)
        require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
            and total == size and hasher.hexdigest() == record["sha256"], "artifact changed/hash mismatch")
        return b"".join(pieces) if retain else {"bytes": total, "sha256": hasher.hexdigest()}
    finally:
        os.close(fd)


class Custody:
    """Retain 0700 directory identity; exclusive 0600 files; no replacement/removal."""
    def __init__(self, declaration):
        exact(declaration, ("path", "identity"), "custody directory")
        self.path, self.expected = path_text(declaration["path"]), declaration["identity"]
        require(type(self.expected) is list and len(self.expected) == 4, "directory identity shape")
        self.fd = secure_open(self.path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            self.verify()
        except BaseException:
            os.close(self.fd)
            raise
        self.states = {}

    def verify(self):
        info = os.fstat(self.fd)
        require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
            and info.st_uid == os.getuid() and identity(info) == self.expected, "retained 0700 directory identity")
        probe = secure_open(self.path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            require(identity(os.fstat(probe)) == self.expected, "directory path was replaced")
        finally:
            os.close(probe)

    @staticmethod
    def name(name):
        require(type(name) is str and 0 < len(name) <= 128 and "/" not in name
            and name not in (".", "..") and "\0" not in name, "custody member name")
        return name

    def create(self, name):
        self.verify()
        name = self.name(name)
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                     0o600, dir_fd=self.fd)
        self.states[name] = "working"
        try:
            info = os.fstat(fd)
            require(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                and info.st_uid == os.getuid(), "0600 regular file from creation required")
            return fd
        except BaseException:
            os.close(fd)
            raise

    def write_json(self, name, obj, maximum, tokens):
        # Preflight validates exact containers/strings/tokens before either encoding walk.
        plan = encoding(obj, pretty=True, max_bytes=maximum, tokens=tokens)
        fd = self.create(name)
        try:
            size, hasher = 0, hashlib.sha256()
            for piece in chunks(obj, True):
                size += len(piece)
                require(size <= plan["bytes"], "second encoding changed")
                write_all(fd, piece)
                hasher.update(piece)
            require(size == plan["bytes"] and hasher.hexdigest() == plan["sha256"], "emission digest changed")
            os.fsync(fd)
            file_identity = identity(os.fstat(fd))
        finally:
            os.close(fd)
        os.fsync(self.fd)
        self.verify()
        self.states[name] = "pending"
        return {"name": name, **plan, "identity": file_identity, "state": "pending"}

    def publish(self, record, destination):
        self.verify()
        source, destination = self.name(record["name"]), self.name(destination)
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=self.fd)
        try:
            require(identity(os.fstat(fd)) == record["identity"], "pending member replaced")
            # linkat no-replace is atomic on this retained directory. Pending is retained.
            os.link(source, destination, src_dir_fd=self.fd, dst_dir_fd=self.fd, follow_symlinks=False)
            self.states[destination] = "published"
            observed = os.stat(destination, dir_fd=self.fd, follow_symlinks=False)
            require(stat.S_ISREG(observed.st_mode) and identity(observed) == record["identity"], "publication identity")
            os.fsync(self.fd)
            self.states[destination] = "durable"
        finally:
            os.close(fd)
        self.verify()
        observed = read_record({"path": self.path + "/" + destination,
            "bytes": record["bytes"], "sha256": record["sha256"]})
        require(observed["sha256"] == record["sha256"], "published byte verification")
        self.states[destination] = "verified"
        return {**record, "name": destination, "state": "verified"}

    def close(self):
        os.close(self.fd)


def write_all(fd, data):
    offset = 0
    while offset < len(data):
        count = os.write(fd, data[offset:])
        require(count > 0, "short write")
        offset += count


class Journal:
    """A finite pre-reserved metadata lane; no recursive accounting of receipts.

    Every frame is checked before encoding. Per-lane frames/bytes are permanently
    partitioned, including refusal frames, so work cannot exhaust cleanup I/O.
    """
    def __init__(self, custody, limits, name):
        self.custody, self.limits, self.name = custody, limits, name
        self.used = {lane: {"events": 0, "bytes": 0} for lane in LANES}
        self.sequence = 0
        self.fd = custody.create(name)
        os.fsync(self.fd)
        os.fsync(custody.fd)

    def emit(self, lane, row):
        require(lane in LANES, "journal lane")
        tree_check(row, tokens=256, string_bytes=256, depth=8)
        pieces = tuple(chunks({"sequence": self.sequence, "lane": lane, **row}))
        size = sum(map(len, pieces)) + 1
        limit, used = self.limits[lane], self.used[lane]
        require(size <= limit["line_bytes"] and used["events"] < limit["events"]
            and size <= limit["bytes"] - used["bytes"], "journal protected envelope exhausted")
        frame = b"".join(pieces) + b"\n"
        mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        primary = None
        try:
            used["events"] += 1
            used["bytes"] += size
            self.sequence += 1
            self.custody.verify()
            write_all(self.fd, frame)
            os.fsync(self.fd)
            self.custody.verify()
        except BaseException as error:
            primary = error
            raise
        finally:
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            except BaseException:
                if primary is None:
                    raise

    def close(self):
        os.close(self.fd)


class PhaseBudget:
    """Duck protocol for the audited helper graph, never Q/M admission/Budget.

    Whole, cleanup, API and metadata allowances are claimed by ROOT first.
    Helper debits reserve units; unchanged helper wrappers do not universally
    report return boundaries, so their unresolved entry outcomes stay UNKNOWN.
    The separate graph/API outcomes have exact attempted/completed/failed counts.
    """
    def __init__(self, packet, root, clocks, journal, *, root_closeout=False):
        self.packet, self.root, self.clocks, self.journal = packet, root, clocks, journal
        self.root_closeout, self.lane = root_closeout, "control" if root_closeout else "work"
        self.reservation = freeze({"resources": packet["resources"]})
        self.decoder_limits = freeze(packet["decoder_limits"])
        self.caps = freeze(packet["helper_caps"])
        self.hidden_caps = freeze(packet["hidden_caps"])
        self.used = {lane: dict.fromkeys(HELPER_KEYS, 0) for lane in LANES}
        self.hidden_used = {lane: dict.fromkeys(HIDDEN_KEYS, 0) for lane in LANES}
        self.buffers = BufferReservation(packet["buffer_plan"], packet["storage_limits"])
        self.operations, self.api_reserved, self.api_receipt = {}, False, None
        self.journal_error = None
        # All bookkeeping itself was pre-reserved by claim.whole, not recursively debited.
        self.record(self.lane, {"kind": "phase_open", "parent": root_closeout})

    def record(self, lane, row):
        try:
            self.journal.emit(lane, row)
        except BaseException as error:
            if self.journal_error is None:
                self.journal_error = error
            # Protected cleanup was permanently funded before work. Loss of its
            # local journal must not prevent an otherwise authorised release.
            # It makes the attempt STOP/UNKNOWN, never a successful candidate.
            if lane != "cleanup":
                raise

    def switch(self, lane):
        allowed = ({"control", "custody"} if self.root_closeout else {"work", "cleanup", "custody"})
        require(lane in allowed, "phase lane")
        require(not (self.lane in {"cleanup", "custody"} and lane == "work"), "work cannot resume")
        self.lane = lane
        self.clocks.check(lane)

    def gate(self, lane=None):
        lane = self.lane if lane is None else lane
        self.clocks.check(lane)
        self.root.call("gate." + lane, {"attempt_id": self.packet["attempt_id"], "lane": lane})

    def debit(self, operation, units=1):
        require(operation in HELPER_KEYS and operation not in FORBIDDEN_KEYS, "unknown/forbidden helper operation")
        uint(units, "helper debit units")
        self.gate()
        cap, used = self.caps[self.lane][operation], self.used[self.lane][operation]
        require(cap > 0 and units <= cap - used, "helper cap exhausted before entry: " + operation)
        self.used[self.lane][operation] += units
        # If journalling fails after this reservation, it remains spent, not refunded.
        self.record(self.lane, {"kind": "helper_reserved", "operation": operation, "units": units})

    def complete(self, operation):
        # Optional legacy protocol: reject unpaired unsupported completion rather than invent one.
        require(operation in HELPER_KEYS, "unknown completion")
        self.record(self.lane, {"kind": "helper_completion_observed", "operation": operation})

    def uncertain(self, operation):
        require(operation in HELPER_KEYS, "unknown uncertain operation")
        self.record(self.lane, {"kind": "helper_outcome_UNKNOWN", "operation": operation})

    def reserve_api_once(self):
        require(not self.root_closeout and not self.api_reserved, "API reservation reuse refused")
        self.gate("work")
        self.api_reserved = True
        # One global reservation of each exact A counter, distinct from helper/map metrics.
        self.record("work", {"kind": "API_six_reserved_once", **self.packet["api_caps"]})

    def reserve_operation(self, name):
        allowed = ROOT_CLOSEOUT_OPS if self.root_closeout else CHILD_OPS
        require(name in allowed and name not in self.operations, "unknown/repeated graph operation")
        lane = allowed[name]
        # A cleanup allowance can be reserved during work before acquisition.
        # Its cost owner does not change the current execution lane.
        self.gate()
        cost = self.packet["operation_costs"][name]
        for key, amount in cost.items():
            require(amount <= self.hidden_caps[lane][key] - self.hidden_used[lane][key], "hidden cap before entry: " + key)
        row = {"lane": lane, "reserved": 1, "attempted": 0, "completed": 0, "failed": 0,
               "hidden_entry_UNKNOWN": 0}
        self.operations[name] = row
        for key, amount in cost.items():
            self.hidden_used[lane][key] += amount
        self.record(lane, {"kind": "graph_reserved", "operation": name})
        return name

    def invoke(self, name, function, *args, reserved=False, retain=None, **kwargs):
        if not reserved:
            self.reserve_operation(name)
        row = self.operations[name]
        require(row["attempted"] == 0 and not row["hidden_entry_UNKNOWN"], "operation retry refused")
        self.gate(row["lane"])
        # Journal and local attempt both precede entry; a crash can leave an unfinished UNKNOWN.
        self.record(row["lane"], {"kind": "graph_attempt", "operation": name})
        row["attempted"] = 1
        if retain is not None:
            require(type(retain) is ReturnedResource and not retain.returned
                    and name in {"snapshot", "session_enter"}, "resource handoff owner")
        mask = (signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
                if retain is not None else None)
        primary = None
        try:
            try:
                result = function(*args, **kwargs)
            except BaseException:
                row["failed"] = 1
                try:
                    self.record(row["lane"], {"kind": "graph_failed", "operation": name})
                except BaseException:
                    pass
                raise
            if retain is not None:
                retain.value, retain.returned = result, True
            row["completed"] = 1
            self.record(row["lane"], {"kind": "graph_completed", "operation": name})
            return result
        except BaseException as error:
            primary = error
            raise
        finally:
            if mask is not None:
                # A pending work TERM may now raise, after ownership is retained.
                # A blocked native acquisition can still hit the external hard cut.
                try:
                    signal.pthread_sigmask(signal.SIG_SETMASK, mask)
                except BaseException:
                    if primary is None:
                        raise

    def hidden_release_unknown(self):
        # Overlay/Q release occurs before a complete snapshot can reach this caller.
        # Absence of a note cannot distinguish no entry, completion or release failure.
        row = self.operations["snapshot_release"]
        row["hidden_entry_UNKNOWN"] = 1
        self.record("cleanup", {"kind": "snapshot_hidden_release_UNKNOWN", "operation": "snapshot_release"})

    def reconcile_api(self, local):
        receipt = local.receipt()
        require(receipt["caps"] == self.packet["api_caps"], "API counter binding changed")
        reserved, attempted = receipt["used"]["getters"], receipt["attempted"]
        completed, failed = receipt["completed"], receipt["failed"]
        require(0 <= completed + failed <= attempted <= reserved, "API outcome arithmetic")
        receipt.update(reserved_not_entered=reserved - attempted,
                       unfinished_UNKNOWN=attempted - completed - failed)
        self.api_receipt = receipt
        return receipt

    def receipt(self):
        graph = {}
        for name, row in self.operations.items():
            graph[name] = {**row, "reserved_not_entered": row["reserved"] - row["attempted"],
                          "unfinished_UNKNOWN": row["attempted"] - row["completed"] - row["failed"]}
        return {"helper_reserved": self.used, "helper_entry_outcomes": "UNOBSERVED unless separately recorded; not inferred from debit",
            "hidden_reserved": self.hidden_used, "graph": graph, "API": self.api_receipt,
            "buffers": self.buffers.receipt(),
            "API_reserved_once": self.api_reserved, "refunds": False,
            "journal_integrity": "UNKNOWN" if self.journal_error is not None else "local_observed",
            "journal": {"sequence": self.journal.sequence, "used": self.journal.used}}


class FailureEnvelope:
    """Preserve the first observed exception object and bounded secondary evidence."""
    def __init__(self):
        self.primary, self.tb, self.records = None, None, []
        self.recording_UNKNOWN = False

    def retain(self, error, stage):
        if self.primary is None:
            self.primary, self.tb = error, error.__traceback__
        try:
            if len(self.records) < 8:
                locations, cursor = [], error.__traceback__
                while cursor is not None and len(locations) < 6:
                    code = cursor.tb_frame.f_code
                    locations.append([code.co_name[:96], cursor.tb_lineno])
                    cursor = cursor.tb_next
                self.records.append({"stage": stage[:64], "identity": id(error),
                    "type": type(error).__name__[:96], "locations": locations,
                    "is_primary": error is self.primary})
        except BaseException:
            self.recording_UNKNOWN = True

    def raise_primary(self):
        if self.primary is not None:
            raise self.primary.with_traceback(self.tb)


class PinnedSourceLoader(importlib.abc.Loader):
    def __init__(self, owner, name, entry):
        self.owner, self.name, self.entry = owner, name, entry

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        entry = self.entry
        if entry["kind"] == "namespace":
            module.__file__ = None
            module.__path__ = [entry["path"]]
            module.__spec__.submodule_search_locations = [entry["path"]]
        else:
            raw = read_record({key: entry[key] for key in ("path", "sha256", "bytes")}, retain=True)
            # Runtime only: authenticated exact bytes, in-memory compile, no pyc.
            code = compile(raw, entry["path"], "exec", dont_inherit=True)
            exec(code, module.__dict__)
        self.owner.verify_module(self.name, module)


class PinnedFinder(importlib.abc.MetaPathFinder):
    def __init__(self, sources):
        self.sources = sources
        self.manifest = parse_json(read_record(sources["manifest_ref"], retain=True),
                                   maximum=8388608, tokens=2000000)
        validate_manifest(sources, self.manifest)
        self.namespaces = {name.split(".")[0] for name in self.manifest}
        self.loaded = {}

    def find_spec(self, fullname, path=None, target=None):
        require("paper_m1_kinematic_surface" not in fullname, "G import forbidden")
        if fullname in self.manifest:
            entry = self.manifest[fullname]
            if entry["kind"] == "extension":
                read_record({key: entry[key] for key in ("path", "sha256", "bytes")})
                loader = importlib.machinery.ExtensionFileLoader(fullname, entry["path"])
                # Immutable mount/loader graph evidence is separately required. A
                # Python pathname check cannot seal the OS dynamic loader's races.
                return importlib.util.spec_from_file_location(fullname, entry["path"], loader=loader,
                    submodule_search_locations=[str(Path(entry["path"]).parent)] if entry["package"] else None)
            loader = PinnedSourceLoader(self, fullname, entry)
            spec = importlib.machinery.ModuleSpec(fullname, loader, origin=entry["path"], is_package=entry["package"])
            if entry["kind"] != "namespace":
                spec.has_location = True
            if entry["package"]:
                spec.submodule_search_locations = [entry["path"] if entry["kind"] == "namespace"
                                                   else str(Path(entry["path"]).parent)]
            return spec
        require(fullname.split(".")[0] not in self.namespaces, "unmanifested target transitive import")
        # Only stdlib modules may fall through the exact target manifest.
        require(fullname.split(".")[0] in sys.stdlib_module_names, "unmanifested dependency import")
        for finder in (importlib.machinery.BuiltinImporter, importlib.machinery.FrozenImporter):
            spec = finder.find_spec(fullname, path)
            if spec is not None:
                return spec
        spec = importlib.machinery.PathFinder.find_spec(fullname, list(self.sources["stdlib_roots"]) if path is None else path)
        require(spec is not None and self.stdlib_origin(spec.origin), "foreign stdlib import")
        return spec

    def stdlib_origin(self, filename):
        if filename in ("built-in", "frozen"):
            return True
        return (type(filename) is str and not any(part in {"site-packages", "dist-packages"} for part in Path(filename).parts)
            and any(Path(filename).is_relative_to(root) for root in self.sources["stdlib_roots"]))

    def verify_module(self, name, module):
        entry = self.manifest[name]
        require(module.__name__ == name and module.__spec__.name == name, "mixed module alias")
        if entry["kind"] == "namespace":
            require(module.__file__ is None and list(module.__path__) == [entry["path"]], "namespace binding changed")
        else:
            require(module.__file__ == entry["path"] and module.__spec__.origin == entry["path"], "module __file__/origin mismatch")
        self.loaded[name] = module

    def verify_loaded(self, *, hash_files=False):
        identities = {}
        for name, module in tuple(sys.modules.items()):
            if name in self.manifest:
                self.verify_module(name, module)
                require(id(module) not in identities, "module installed under multiple aliases")
                identities[id(module)] = name
            elif name.split(".")[0] in self.namespaces:
                raise Stop("unmanifested loaded target alias")
        if hash_files:
            for entry in self.manifest.values():
                if entry["kind"] != "namespace":
                    read_record({key: entry[key] for key in ("path", "sha256", "bytes")})


@contextmanager
def import_pinned_sources(sources):
    """ROOT installs the overlay at its truthful frozen-root relative pathname.

    The bundled loose overlay is REFERENCE ONLY and cannot serve as that root.
    The full transitive manifest, stdlib roots, immutable filesystem/extension
    loader evidence and caller source disposition must already be ROOT-bound.
    """
    finder = PinnedFinder(sources)
    require(not any(name.split(".")[0] in finder.namespaces for name in sys.modules), "fresh target interpreter required")
    finder.verify_loaded(hash_files=True)
    old_path, old_meta, old_bytecode = list(sys.path), list(sys.meta_path), sys.dont_write_bytecode
    sys.path[:] = [sources["runner_root"], sources["api_root"], *sources["dependency_roots"], *sources["stdlib_roots"]]
    sys.meta_path[:] = [finder]
    sys.dont_write_bytecode = True
    try:
        A = importlib.import_module(A_NAME)
        M = importlib.import_module(M_NAME)
        Q = importlib.import_module(Q_NAME)
        E = importlib.import_module(E_NAME)
        finder.verify_loaded()
        require(M.q is Q and M.anchor.q is Q and M.fixed is sys.modules["runners.paper_m1_fixed_two_pass"]
            and Q.model is sys.modules["problems.paper_bubble"] and E.model is Q.model,
            "mixed helper object graph")
        require(str(M.ROOT) == sources["runner_root"] and str(Q.ROOT) == sources["runner_root"]
            and str(E.ROOT) == sources["runner_root"], "helper computed root mismatch")
        require(A.__file__ == finder.manifest[A_NAME]["path"] and A.COUNTERS == API_KEYS,
                "accepted A identity/counters")
        require(Q.CAPS == Q_KEYS and M.fixed.CAPS == FIXED_KEYS and M.CAPS == HELPER_KEYS,
                "imported operation union changed")
        yield A, M, Q, E, finder
    finally:
        # No sys.modules pruning: this interpreter must terminate, never be reused.
        sys.path[:], sys.meta_path[:], sys.dont_write_bytecode = old_path, old_meta, old_bytecode


def validate_sources(sources):
    exact(sources, ("runner_root", "api_root", "dependency_roots", "stdlib_roots", "manifest_ref",
                    "physical_model_commit", "helper_overlay_sha256", "accepted_A_sha256",
                    "dependency_commit", "native_core_sha256"), "sources")
    require(sources["physical_model_commit"] == MODEL and sources["helper_overlay_sha256"] == M_HASH
        and sources["accepted_A_sha256"] == A_HASH and sources["dependency_commit"] == DEPENDENCY
        and sources["native_core_sha256"] == CORE, "separate source identity binding")
    for key in ("runner_root", "api_root"):
        path_text(sources[key])
    for key in ("dependency_roots", "stdlib_roots"):
        require(type(sources[key]) is list and 1 <= len(sources[key]) <= 16, "source root list")
        for value in sources[key]:
            path_text(value)
    reference = exact(sources["manifest_ref"], ("path", "sha256", "bytes"), "source manifest reference")
    path_text(reference["path"])
    require(sha(reference["sha256"]) and 0 < uint(reference["bytes"], "manifest bytes") <= 8388608,
            "finite hash-bound source manifest")


def validate_manifest(sources, manifest):
    require(type(manifest) is dict and len(manifest) <= 4096 and set(PINS) <= set(manifest), "complete exact-source manifest required")
    seen, core_seen = set(), False
    for name, entry in manifest.items():
        require(type(name) is str and len(name) <= 512
            and all(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", part) for part in name.split(".")),
            "safe exact module fullname")
        exact(entry, ("path", "sha256", "bytes", "kind", "package"), "source entry")
        path = path_text(entry["path"])
        require(path not in seen and sha(entry["sha256"]) and entry["sha256"] != G_HASH
            and "paper_m1_kinematic_surface" not in name and "paper_m1_kinematic_surface" not in path,
            "source alias/G refused")
        seen.add(path)
        uint(entry["bytes"], "finite source bytes")
        require(entry["kind"] in {"source", "extension", "namespace"} and type(entry["package"]) is bool, "source kind")
        if name.startswith(("runners", "problems")):
            require(Path(path).is_relative_to(sources["runner_root"]), "foreign runner/model root")
        elif name == A_NAME:
            require(Path(path).is_relative_to(sources["api_root"]), "foreign accepted API root")
        else:
            require(any(Path(path).is_relative_to(root) for root in sources["dependency_roots"]), "foreign dependency root")
        if name in PINS:
            require(entry["sha256"] == PINS[name] and entry["kind"] == "source", "frozen source pin mismatch")
        if entry["kind"] == "namespace":
            require(entry["package"] and entry["bytes"] == 0 and entry["sha256"]
                == hashlib.sha256((name + "\0" + path).encode()).hexdigest(), "namespace declaration identity")
        elif entry["kind"] == "extension":
            require(entry["bytes"] > 0, "empty extension")
        core_seen |= entry["kind"] == "extension" and entry["sha256"] == CORE
    require(core_seen, "native core transitive identity absent")
    for name, relative in ((M_NAME, "runners/paper_current_m1_spectrum.py"),
                           (Q_NAME, "runners/paper_stationary_reconstruction.py"),
                           (E_NAME, "runners/extract_paper_port.py")):
        require(manifest[name]["path"] == sources["runner_root"] + "/" + relative, "overlay/helper literal installation")


def validate_packet(packet):
    keys = ("schema", "status", "attempt_id", "scope", "evidence", "sources", "inputs", "companions",
            "candidate", "map_binding", "time_frame", "resources", "clocks", "decoder_limits",
            "helper_caps", "hidden_caps", "operation_costs", "api_caps", "api_limits", "journal_limits",
            "metadata_limits", "buffer_plan", "storage_limits", "directories", "parent", "contracts")
    exact(packet, keys, "request")
    require(packet["schema"] == "stone-M25-one-base-request/v1" and packet["status"] == "REQUEST", "frozen NULL/STOP template is not a runtime request")
    no_nulls(packet)
    require(type(packet["attempt_id"]) is str and 1 <= len(packet["attempt_id"]) <= 96, "one fresh attempt identity")
    require(packet["scope"] == {"case": "q633/M19", "branch": "I", "Ca": -0.0016, "Bo": 1.56,
        "cases": 1, "attempts": 1, "searches": 0, "original_eigenbank": "EXCLUDED",
        "capture": "both-phase-all-aliases-intersections-three-physical-velocities"}, "one-case contract changed")
    exact(packet["evidence"], ROLES, "separate ROOT evidence roles")
    exact(packet["contracts"], ("native_returns", "alias_lifetime", "C1_all_routes", "periodic_closure",
        "state_callbacks", "funding_ownership", "kernel_tree_watchdog", "source_immutability", "parent_custody"), "ROOT contracts")
    for value in packet["evidence"].values():
        exact(value, ("path", "sha256", "bytes"), "evidence reference")
        path_text(value["path"])
        require(sha(value["sha256"]) and uint(value["bytes"], "evidence size") > 0, "evidence reference binding")
    for value in packet["contracts"].values():
        require(type(value) is dict and value, "separate substantive ROOT contract required")
    validate_sources(packet["sources"])
    exact(packet["api_caps"], API_KEYS, "API caps")
    for key, cap in packet["api_caps"].items():
        require(0 < uint(cap, "API finite cap") <= API_STOP[key], "API STOP ceiling")
    exact(packet["api_limits"], LIMIT_STOP, "API limits")
    for key, cap in packet["api_limits"].items():
        require(0 < uint(cap, "API limit") <= LIMIT_STOP[key], "API limit STOP")
    exact(packet["decoder_limits"], ("max_encoded_bytes", "max_decoded_bytes", "max_header_bytes"), "decoder limits")
    for key, maximum in (("max_encoded_bytes", 268435456), ("max_decoded_bytes", 268435456), ("max_header_bytes", 16384)):
        require(0 < uint(packet["decoder_limits"][key], "decoder bound") <= maximum, "decoder STOP")
    for label, names in (("helper_caps", HELPER_KEYS), ("hidden_caps", HIDDEN_KEYS)):
        exact(packet[label], LANES, label)
        for lane, caps in packet[label].items():
            exact(caps, names, label + " " + lane)
            for key, value in caps.items():
                uint(value, label + " cap")
                if label == "helper_caps" and key in FORBIDDEN_KEYS:
                    require(value == 0, "forbidden helper cap must be zero")
                if label == "helper_caps" and lane in {"custody", "control"}:
                    require(value == 0, "no helper/native authority in custody/control lanes")
    exact(packet["operation_costs"], ALL_OPS, "complete operation graph costs")
    totals = {lane: dict.fromkeys(HIDDEN_KEYS, 0) for lane in LANES}
    for name, cost in packet["operation_costs"].items():
        exact(cost, HIDDEN_KEYS, "full cost vector")
        for key, value in cost.items():
            totals[ALL_OPS[name]][key] += uint(value, "operation maximum")
    require(totals == packet["hidden_caps"], "whole hidden graph must reconcile exactly, no unowned reserve")
    limits = packet["storage_limits"]
    exact(limits, ("numeric_live_bytes", "numeric_buffers", "returned_storage_bytes", "traffic_bytes",
                   "read_bytes", "write_bytes", "owned_members", "owned_bytes"), "storage STOP limits")
    maxima = dict(numeric_live_bytes=8589934592, numeric_buffers=262144, returned_storage_bytes=34359738368,
                  traffic_bytes=137438953472, read_bytes=68719476736, write_bytes=17179869184,
                  owned_members=512, owned_bytes=201326592)
    for key, value in limits.items():
        require(0 < uint(value, "storage maximum") <= maxima[key], "storage STOP ceiling")
    BufferReservation(packet["buffer_plan"], limits)
    for metric, bound in (("returned_storage_bytes", "returned_storage_bytes"),
                          ("allocation_traffic_bytes", "traffic_bytes"), ("read_bytes", "read_bytes"),
                          ("write_bytes", "write_bytes")):
        require(sum(row[metric] for row in totals.values()) <= limits[bound], "cumulative hidden storage/IO STOP")
    for metric, expected in (("volume_integrations", 3), ("frame_reads", 3), ("polyline_walks", 3),
                             ("layout_walks", 4), ("pin_walks", 5), ("process_walks", 4)):
        require(sum(row[metric] for row in totals.values()) == expected, "nonzero hidden preservation work")
    release = packet["operation_costs"]["snapshot_release"]
    require(release["release_calls"] == 1 and release["release_note_attempts"] == 1,
            "pre-reserve one mutually exclusive returned/failed-augmentation release and fixed note")
    require(packet["operation_costs"]["session_exit"]["context_exits"] == 1, "context exit reserve")
    # Fixed visible helper counts; variable coverage/decoder/storage/replay require external proof.
    for lane, expected in (("work", {"construct": 1, "initialise": 1, "load_state": 1,
            "signature_calls": 4, "snapshot": 5, "save_state": 5, "restore": 0}),
            ("cleanup", {"construct": 0, "initialise": 0, "load_state": 1,
            "signature_calls": 1, "snapshot": 1, "save_state": 1, "restore": 1})):
        for key, value in expected.items():
            require(packet["helper_caps"][lane][key] == value, "five-signature/six-save lifecycle partition")
    exact(packet["journal_limits"], LANES, "journal protected lanes")
    for value in packet["journal_limits"].values():
        exact(value, ("events", "bytes", "line_bytes"), "journal bound")
        require(4 <= uint(value["events"], "journal events") <= 32768
            and 1024 <= uint(value["line_bytes"], "journal line") <= 4096
            and value["events"] * value["line_bytes"] <= uint(value["bytes"], "journal bytes") <= 33554432,
            "pre-reserved metadata envelope")
    # Child and external ROOT manual closeout own separate custody partitions.
    # Work/cleanup are child-only; control is ROOT-only; custody is prepaid twice.
    require(sum(row["events"] for row in packet["journal_limits"].values())
            + packet["journal_limits"]["custody"]["events"] <= 32768
        and sum(row["bytes"] for row in packet["journal_limits"].values())
            + packet["journal_limits"]["custody"]["bytes"] <= 33554432,
        "whole journal STOP ceiling")
    exact(packet["metadata_limits"], ("tokens", "input_map_bytes", "payload_bytes", "receipt_bytes", "refusal_bytes"), "metadata limits")
    meta = packet["metadata_limits"]
    for value in meta.values():
        require(uint(value, "metadata cap") > 0, "metadata cap positive")
    require(meta["tokens"] <= 200000000 and meta["input_map_bytes"] <= 67108864
        and meta["payload_bytes"] <= 67108864 and meta["receipt_bytes"] <= 8388608
        and len(FALLBACK) <= meta["refusal_bytes"] <= 8192, "metadata STOP ceilings")
    exact(packet["inputs"], ("case", "state", "map", "msh", "geo_unrolled", "referenced_meshes"), "only allowed inputs; no eigenbank")
    for key in ("case", "state", "map", "msh", "geo_unrolled"):
        record = packet["inputs"][key]
        exact(record, ("path", "sha256", "bytes"), "input reference")
        path_text(record["path"])
        require(sha(record["sha256"]) and uint(record["bytes"], "input bytes") > 0, "input binding")
    meshes = packet["inputs"]["referenced_meshes"]
    require(type(meshes) is list and len(meshes) <= 128, "snapshot referenced mesh closure bound")
    for record in meshes:
        exact(record, ("path", "sha256", "bytes"), "mesh reference")
        path_text(record["path"])
        require(sha(record["sha256"]) and uint(record["bytes"], "mesh bytes") > 0, "mesh binding")
    require(packet["inputs"]["case"]["bytes"] <= 1048576
        and packet["inputs"]["map"]["bytes"] <= meta["input_map_bytes"], "metadata input bounds")
    exact(packet["companions"], ("msh", "geo_unrolled", "exchange"), "companions")
    require(packet["companions"]["msh"] == packet["inputs"]["msh"]
        and packet["companions"]["geo_unrolled"] == packet["inputs"]["geo_unrolled"], "companion bindings")
    exchange = packet["companions"]["exchange"]
    require(type(exchange) is dict and len(exchange) <= 128, "mesh exchange closure")
    allowed_meshes = {record["path"] for record in meshes} | {packet["inputs"]["msh"]["path"]}
    require(set(exchange.values()) <= allowed_meshes, "exchange target outside bound mesh closure")
    for key in exchange:
        require(type(key) is str and "\0" not in key and len(key) <= 4096, "literal original mesh spelling")
    exact(packet["candidate"], ("layout", "bc_marker", "stationary_signature_sha256", "solver_settings"), "candidate")
    require(packet["candidate"]["bc_marker"] in {"init", "stationary", "transient"}
        and sha(packet["candidate"]["stationary_signature_sha256"]), "literal NON-EIGEN stationary marker/signature")
    require(type(packet["candidate"]["layout"]) is dict and packet["candidate"]["layout"].get("base_mode") == 0
        and packet["candidate"]["layout"].get("mode_setup") == "azimuthal", "m0 AZ layout")
    settings = packet["candidate"]["solver_settings"]
    require(settings == {"tol": 1e-10, "maxit": 1, "ncv": 10, "infinite_eigenvalue_cutoff": 1e-12},
        "unused constructor settings require exact separately qualified proposal")
    exact(packet["map_binding"], ("file_sha256", "r1_sha256", "compact_sha256"), "three map digests")
    require(all(sha(value) for value in packet["map_binding"].values())
        and packet["map_binding"]["file_sha256"] == packet["inputs"]["map"]["sha256"], "map file binding")
    exact(packet["time_frame"], ("time", "frame", "control_sha256"), "time/frame")
    require(type(packet["time_frame"]["time"]) in (float, int)
        and packet["time_frame"]["frame"] == "front-tip-relative-ALE"
        and sha(packet["time_frame"]["control_sha256"]), "qualified time/frame/control")
    exact(packet["resources"], ("host", "cpus", "memory_bytes"), "helper resources")
    resources = packet["resources"]
    require(type(resources["host"]) is str and resources["host"]
        and type(resources["cpus"]) is list and 1 <= len(resources["cpus"]) <= 8
        and resources["cpus"] == sorted(set(resources["cpus"]))
        and all(type(value) is int and value >= 0 for value in resources["cpus"])
        and 0 < uint(resources["memory_bytes"], "tree memory STOP") <= 34359738368, "resource ceilings")
    exact(packet["directories"], ("work", "custody"), "owned directories")
    for value in packet["directories"].values():
        exact(value, ("path", "identity"), "retained directory declaration")
        path_text(value["path"])
        require(type(value["identity"]) is list and len(value["identity"]) == 4
            and value["identity"][-1] == 0o700, "ROOT retained directory identity")
    require(packet["directories"]["work"]["path"] != packet["directories"]["custody"]["path"], "separate work/custody")
    exact(packet["parent"], ("child_pid", "child_start_identity", "whole_claim_receipt_sha256"), "parent actual process binding")
    require(uint(packet["parent"]["child_pid"], "child PID") > 0
        and sha(packet["parent"]["child_start_identity"])
        and sha(packet["parent"]["whole_claim_receipt_sha256"]), "parent identities")
    return packet


def authenticate(raw, root_authenticator, capability, lane="work"):
    root = RootGateway(root_authenticator, capability, raw)
    packet = validate_packet(parse_json(raw))
    validate_contracts(packet)
    # Every role is independently checked by the real ROOT authenticator. These
    # references/assertions never become proof because their JSON happens to say true.
    for role in ROLES:
        root.call("evidence." + role, {"role": role, "reference": packet["evidence"][role],
            "packet_sha256": root.packet_sha256})
    clocks = Clocks.bind(packet["clocks"], lane)
    return packet, root, clocks


def input_preflight(packet):
    inputs, maximum = packet["inputs"], packet["metadata_limits"]
    for name in ("state", "msh", "geo_unrolled"):
        read_record(inputs[name])
    for record in inputs["referenced_meshes"]:
        read_record(record)
    case = parse_json(read_record(inputs["case"], retain=True))
    require(type(case) is dict and case.get("physics", {}).get("ca_in") == -0.0016
        and case["physics"].get("bond") == 1.56, "actual q633 I Ca/Bo changed")
    original = parse_json(read_record(inputs["map"], retain=True), maximum=maximum["input_map_bytes"], tokens=maximum["tokens"])
    compact = encoding(original, tokens=maximum["tokens"])
    r1 = encoding(original, pretty=True, tokens=maximum["tokens"])
    require(compact["sha256"] == packet["map_binding"]["compact_sha256"]
        and r1["sha256"] == packet["map_binding"]["r1_sha256"], "distinct compact/R1 map binding")
    # The exact retained M19 input has no selected hanging slots. Combined with
    # A's early mismatch refusal and the immutable getter interval, every
    # admitted master getter takes the native source's empty-vector branch.
    for mesh in original["meshes"]:
        for element in mesh["elements"]:
            for field in ("velocity_x", "velocity_y", "velocity_phi"):
                for slot in element["fields"][field]:
                    require(slot.get("hanging") is False and slot.get("masters") == [],
                            "M25 original selected slot must have no hanging masters")
    # This read/dual encoding traffic belongs to input_preflight's hidden envelope;
    # A independently rewalks/re-encodes both formats and charges its six counters.
    return case, original, {"compact": compact, "R1": r1}


def child_entry(raw, *, root_authenticator=None, capability=None):
    """One process, one case, one attempt; only returns a CONDITIONAL pending record.

    ROOT must invoke this in the authenticated fresh child process and observe
    its real exit for ROOT's manual closeout. No subprocess, launch, claim
    minting, scheduler control or watchdog implementation lives here.
    """
    packet, root, clocks = authenticate(raw, root_authenticator, capability)
    require(os.getpid() == packet["parent"]["child_pid"], "fresh child PID mismatch")
    claim = root.call("claim.whole", {"attempt_id": packet["attempt_id"], "helper_caps": packet["helper_caps"],
        "hidden_caps": packet["hidden_caps"], "api_caps": packet["api_caps"],
        "journal_limits": packet["journal_limits"], "operation_costs_sha256": digest(packet["operation_costs"])})
    require(claim.receipt_sha256 == packet["parent"]["whole_claim_receipt_sha256"], "whole claim receipt binding")
    custody = work = journal = budget = None
    importer = session = None
    imported = entered = False
    saved = local = payload = problem = None
    session_result, snapshot_result = ReturnedResource(), ReturnedResource()
    errors = FailureEnvelope()
    disposition = {"snapshot": "NOT_ENTERED", "restore": "NOT_ENTERED", "release": "NOT_ENTERED",
        "context_exit": "NOT_ENTERED", "source_exit": "NOT_ENTERED", "parent": "UNOBSERVED",
        "native_cache_identity": "UNKNOWN_THROUGH_TEARDOWN"}
    try:
        custody = Custody(packet["directories"]["custody"])
        work = Custody(packet["directories"]["work"])
        journal = Journal(custody, packet["journal_limits"], "child-journal.jsonl")
        budget = PhaseBudget(packet, root, clocks, journal)
        require(os.getcwd() == work.path, "ROOT launch cwd must equal the bound owned work directory")
        budget.reserve_api_once()
        case, original, map_encoding = budget.invoke("input_preflight", input_preflight, packet)
        importer = import_pinned_sources(packet["sources"])
        A, M, Q, E, finder = budget.invoke("import_scope", importer.__enter__)
        imported = True
        backend = M.NativeBackend()
        budget.invoke("backend_preflight", backend.preflight, budget.reservation["resources"])
        d = {"case": case, "candidate": {"layout": packet["candidate"]["layout"],
             "bc_marker": packet["candidate"]["bc_marker"]},
             "policy": {"solver_settings": packet["candidate"]["solver_settings"]}}
        session = backend.session(d, Path(work.path), budget)
        problem = budget.invoke("session_enter", session.__enter__, retain=session_result)
        entered = True
        budget.invoke("load", backend.load, problem, d, Path(packet["inputs"]["state"]["path"]), packet["companions"])
        # Fund hidden release BEFORE snapshot: augmentation may release before
        # the outer assignment can ever receive a complete M snapshot.
        budget.reserve_operation("snapshot_release")
        disposition["snapshot"] = "UNKNOWN"
        try:
            saved = budget.invoke("snapshot", backend.snapshot, problem, retain=snapshot_result)
        except BaseException:
            if snapshot_result.returned:
                saved = snapshot_result.value
                disposition["snapshot"] = "COMPLETE_RETURNED"
            else:
                disposition["restore"] = "UNKNOWN_NO_COMPLETE_SNAPSHOT"
                disposition["release"] = "UNKNOWN_HIDDEN_ACQUISITION_RELEASE"
                try:
                    budget.hidden_release_unknown()
                except BaseException:
                    pass
            raise
        disposition["snapshot"] = "COMPLETE_RETURNED"
        pre = budget.invoke("pre", backend.prepared_signature, problem)
        require(digest(stationary_identity(saved["before"])) == packet["candidate"]["stationary_signature_sha256"]
            and pre["mode"] == 0 and pre["bc_marker"] == packet["candidate"]["bc_marker"]
            and saved["before"]["time"] == packet["time_frame"]["time"], "actual qualified stationary binding")
        require(backend.additional_constraints_guarded is True, "actual since-construction C1 guard inactive")
        root.call("runtime.bind", {"stationary_signature_sha256": digest(stationary_identity(saved["before"])),
            "full_stationary_signature_sha256": digest(saved["before"]),
            "prepared_sha256": prepared_digest(pre), "map_binding": packet["map_binding"],
            "time_frame": packet["time_frame"], "guard_active": True})
        binding = {"map_sha256": packet["map_binding"]["r1_sha256"],
            "state_sha256": packet["inputs"]["state"]["sha256"],
            "control_sha256": packet["time_frame"]["control_sha256"],
            "preservation_sha256": prepared_digest(pre), "dependency_commit": DEPENDENCY, "model_commit": MODEL,
            "frame": "front-tip-relative-ALE", "qualified_state": True,
            "additional_C1_excluded_since_construction": True}
        required = {phase: ["velocity_x", "velocity_y", "velocity_phi"] for phase in ("liquid", "gas")}
        local = A.Budget(dict(packet["api_caps"]))
        def capture_all():
            quote = api_quote(original, binding, required, packet)
            captured = A.capture(problem, original, binding=binding,
                required_fields=required, budget=local, limits=dict(packet["api_limits"]))
            require(local.used["getters"] == quote["Gget"] and local.used["return_items"] == quote["Iret"],
                    "literal getter/return reservation reconciliation")
            quote["Bemit_repeated"] = local.used["bytes"] - quote["Bin_compact"] - quote["B_R1"] - quote["native_return_bytes"]
            # Each output-tree visit charges exactly one record or one value.
            # The periodic scan declaration is an upper bound, not actual use.
            quote["Te_repeated"] = local.used["records"] + local.used["values"]
            quote["Bscan_observed"] = (local.used["metadata"]
                - quote["base_metadata_without_scan"] - quote["Te_repeated"])
            require(quote["Bemit_repeated"] >= 0
                and 0 <= quote["Bscan_observed"] <= quote["Bscan_upper_bound"],
                "API repeated-emission/periodic-scan accounting")
            quote["Re_repeated"], quote["Ve_repeated"] = local.used["records"], local.used["values"]
            return captured, quote
        payload, literal_quote = budget.invoke("capture", capture_all)
        post = budget.invoke("post", backend.prepared_signature, problem)
        require(pre == post, "post-capture full prepared signature changed")
        def detach():
            plan = encoding(payload, pretty=True, max_bytes=packet["metadata_limits"]["payload_bytes"],
                            tokens=packet["metadata_limits"]["tokens"])
            require(payload["map_sha256"] == packet["map_binding"]["r1_sha256"]
                and payload["map_canonical_sha256"] == packet["map_binding"]["compact_sha256"], "API map digest changed")
            return plan
        payload_plan = budget.invoke("detach", detach)
        budget.reconcile_api(local)
        # Every payload member is now an exact builtin tree, with no native anchors.
        original = pre = post = None
    except BaseException as error:
        errors.retain(error, "work")
    finally:
        # Never let an accounting/refusal error prevent independent cleanup steps.
        if budget is not None:
            # Plain store before any call/eval-breaker: the TERM router can now
            # observe cleanup even if validation or journalling fails next.
            budget.lane = "cleanup"
            try:
                budget.switch("cleanup")
            except BaseException as error:
                errors.retain(error, "cleanup_lane")
        if session_result.returned:
            problem, entered = session_result.value, True
        if snapshot_result.returned:
            saved = snapshot_result.value
            disposition["snapshot"] = "COMPLETE_RETURNED"
        if saved is not None:
            try:
                disposition["restore"] = "UNKNOWN"
                budget.invoke("restore", backend.restore, problem, saved)
                disposition["restore"] = "COMPLETED"
            except BaseException as error:
                errors.retain(error, "restore")
            finally:
                try:
                    disposition["release"] = "UNKNOWN"
                    budget.invoke("snapshot_release", backend.release_snapshot, saved, reserved=True)
                    disposition["release"] = "COMPLETED"
                except BaseException as error:
                    errors.retain(error, "release")
                saved = None
                snapshot_result.value = None
        if local is not None and budget is not None:
            try:
                budget.reconcile_api(local)
            except BaseException as error:
                errors.retain(error, "API_reconcile")
        local = None
        if imported and budget is not None:
            try:
                def release_frames():
                    if errors.primary is not None:
                        E._clear_completed_failure_frames(errors.primary)
                    if payload is not None:
                        tree_check(payload, tokens=packet["metadata_limits"]["tokens"])
                budget.invoke("frame_release", release_frames)
            except BaseException as error:
                errors.retain(error, "frame_release")
        if entered:
            try:
                disposition["context_exit"] = "UNKNOWN"
                suppressed = budget.invoke("session_exit", session.__exit__,
                    type(errors.primary) if errors.primary is not None else None, errors.primary, errors.tb)
                require(not suppressed or errors.primary is None, "session attempted to suppress primary")
                disposition["context_exit"] = "COMPLETED"
            except BaseException as error:
                # E may rethrow the original; it remains exactly the same primary.
                errors.retain(error, "context_exit")
        elif session is not None:
            disposition["context_exit"] = "UNKNOWN_ENTER_DID_NOT_RETURN"
        problem = session = None
        session_result.value = None
        if imported:
            try:
                budget.invoke("source_exit", finder.verify_loaded, hash_files=True)
                disposition["source_exit"] = "COMPLETED"
            except BaseException as error:
                disposition["source_exit"] = "UNKNOWN"
                errors.retain(error, "source_exit")
        if importer is not None:
            try:
                importer.__exit__(None, None, None)
            except BaseException as error:
                errors.retain(error, "import_scope_exit")
        if budget is not None and budget.journal_error is not None:
            errors.retain(budget.journal_error, "protected_cleanup_journal_UNKNOWN")
    try:
        if errors.primary is not None:
            if custody is not None:
                try:
                    # Fixed bounded refusal, pre-reserved outside work/API lanes.
                    fd = custody.create("child-STOP.json")
                    try:
                        write_all(fd, FALLBACK)
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                    os.fsync(custody.fd)
                except BaseException as error:
                    errors.retain(error, "refusal_publication")
            errors.raise_primary()
        budget.switch("custody")
        pending = budget.invoke("stage_candidate", custody.write_json, "pending-interface-base.json", payload,
            packet["metadata_limits"]["payload_bytes"], packet["metadata_limits"]["tokens"])
        require(pending["sha256"] == payload_plan["sha256"] and pending["bytes"] == payload_plan["bytes"], "staged detachment changed")
        result = {"schema": "stone-M25-child-candidate/v1", "status": "CONDITIONAL_PENDING_PARENT",
            "attempt_id": packet["attempt_id"], "packet_sha256": root.packet_sha256, "pending": pending,
            "disposition": disposition, "budget": budget.receipt(), "root_receipts": dict(root.receipts),
            "map_encoding": map_encoding, "scientific_PASS": False, "native_PASS": False}
        result["literal_API_quote"] = literal_quote
        # Reserve receipt operation before snapshotting its accounting. Its own
        # durable completion belongs to the journal, never a self-recursive receipt.
        budget.reserve_operation("child_receipt")
        result["budget"] = budget.receipt()
        budget.invoke("child_receipt", custody.write_json, "child-candidate.json", result,
            packet["metadata_limits"]["receipt_bytes"], packet["metadata_limits"]["tokens"], reserved=True)
        return result
    except BaseException as error:
        errors.retain(error, "publication")
        errors.raise_primary()
    finally:
        for stage, item in (("journal_close", journal), ("work_directory_close", work), ("custody_directory_close", custody)):
            if item is not None:
                try:
                    item.close()
                except BaseException as error:
                    errors.retain(error, stage)
        errors.raise_primary()


def root_read_member(custody, name, maximum):
    custody.verify()
    name = custody.name(name)
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=custody.fd)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and stat.S_IMODE(before.st_mode) == 0o600
            and before.st_uid == os.getuid() and 0 < before.st_size <= maximum, "bounded owned custody member")
        pieces, total = [], 0
        while True:
            piece = os.read(fd, min(1048576, maximum + 1 - total))
            if not piece:
                break
            total += len(piece)
            require(total <= maximum, "custody member grew")
            pieces.append(piece)
        after = os.fstat(fd)
        require(identity(before) == identity(after) and before.st_size == after.st_size == total
            and before.st_mtime_ns == after.st_mtime_ns and before.st_ctime_ns == after.st_ctime_ns,
            "custody member changed")
        raw = b"".join(pieces)
        return raw, {"name": name, "bytes": total, "sha256": hashlib.sha256(raw).hexdigest(),
                     "identity": identity(before), "state": "pending"}
    finally:
        os.close(fd)


def root_audit_child_journal(custody, packet, child):
    """ROOT manual closeout reconciles durable frames after the launcher reap."""
    maximum = sum(item["bytes"] for item in packet["journal_limits"].values())
    raw, record = root_read_member(custody, "child-journal.jsonl", maximum)
    require(raw.endswith(b"\n"), "partial journal frame")
    helper = {lane: dict.fromkeys(HELPER_KEYS, 0) for lane in LANES}
    hidden = {lane: dict.fromkeys(HIDDEN_KEYS, 0) for lane in LANES}
    graph, api_count = {}, 0
    lane_usage = {lane: {"events": 0, "bytes": 0} for lane in LANES}
    sequence = 0
    for line in raw.splitlines(keepends=True):
        require(len(line) <= 4096, "journal line ceiling")
        row = parse_json(line, maximum=4096, tokens=256)
        require(type(row) is dict and row.get("sequence") == sequence and row.get("lane") in LANES,
                "journal sequence/lane")
        sequence += 1
        lane, kind = row["lane"], row.get("kind")
        lane_usage[lane]["events"] += 1
        lane_usage[lane]["bytes"] += len(line)
        limits = packet["journal_limits"][lane]
        require(lane_usage[lane]["events"] <= limits["events"] and lane_usage[lane]["bytes"] <= limits["bytes"]
            and len(line) <= limits["line_bytes"], "journal lane capacity")
        if kind == "phase_open":
            require(sequence == 1 and row.get("parent") is False, "child journal header")
        elif kind == "API_six_reserved_once":
            require(lane == "work" and {key: row[key] for key in API_KEYS} == packet["api_caps"], "API global reservation")
            api_count += 1
        elif kind == "helper_reserved":
            key, units = row["operation"], row["units"]
            require(key in HELPER_KEYS and key not in FORBIDDEN_KEYS, "journal helper key")
            helper[lane][key] += uint(units, "journal units")
            require(helper[lane][key] <= packet["helper_caps"][lane][key], "journal helper cap")
        elif kind == "graph_reserved":
            name = row["operation"]
            require(name in CHILD_OPS and CHILD_OPS[name] == lane and name not in graph, "journal graph reservation")
            graph[name] = {"reserved": 1, "attempted": 0, "completed": 0, "failed": 0}
            for key, amount in packet["operation_costs"][name].items():
                hidden[lane][key] += amount
        elif kind in {"graph_attempt", "graph_completed", "graph_failed"}:
            name = row["operation"]
            require(name in graph and CHILD_OPS[name] == lane, "journal graph event before reservation")
            field = {"graph_attempt": "attempted", "graph_completed": "completed", "graph_failed": "failed"}[kind]
            require(graph[name][field] == 0, "duplicate graph outcome")
            graph[name][field] = 1
            require(graph[name]["completed"] + graph[name]["failed"] <= graph[name]["attempted"], "graph outcome ordering")
        elif kind in {"helper_completion_observed", "helper_outcome_UNKNOWN", "snapshot_hidden_release_UNKNOWN"}:
            # A successful selected graph has no unresolved helper-return or hidden release event.
            raise Stop("child journal contains unresolved/failure-only outcome")
        else:
            raise Stop("unknown child journal frame")
    require(api_count == 1 and helper == child["budget"]["helper_reserved"]
        and hidden == child["budget"]["hidden_reserved"], "exact child reservation reconciliation")
    require(set(graph) == set(CHILD_OPS) and all(row == {"reserved": 1, "attempted": 1, "completed": 1, "failed": 0}
        for row in graph.values()), "actual child graph completion is incomplete")
    for lane in ("work", "cleanup"):
        for key in ("construct", "initialise", "load_state", "signature_calls", "snapshot", "save_state", "restore"):
            require(helper[lane][key] == packet["helper_caps"][lane][key], "visible lifecycle count mismatch")
    return {"journal": record, "helper_reserved": helper, "hidden_reserved": hidden,
        "graph": graph, "API_reservations": api_count, "journal_usage": lane_usage,
        "helper_native_return_completion": "ROOT_EXTERNAL_EVIDENCE_REQUIRED"}


def root_validate_child(packet, root, child):
    require(type(child) is dict and child.get("schema") == "stone-M25-child-candidate/v1"
        and child.get("status") == "CONDITIONAL_PENDING_PARENT" and child.get("packet_sha256") == root.packet_sha256
        and child.get("attempt_id") == packet["attempt_id"], "child conditional identity")
    disposition = child["disposition"]
    require(disposition["snapshot"] == "COMPLETE_RETURNED"
        and all(disposition[key] == "COMPLETED" for key in ("restore", "release", "context_exit", "source_exit"))
        and disposition["parent"] == "UNOBSERVED"
        and disposition["native_cache_identity"] == "UNKNOWN_THROUGH_TEARDOWN", "child cleanup preservation incomplete")
    api = child["budget"]["API"]
    require(type(api) is dict and api["caps"] == packet["api_caps"]
        and api["attempted"] == api["completed"] == api["used"]["getters"]
        and api["failed"] == api["reserved_not_entered"] == api["unfinished_UNKNOWN"] == 0,
        "API getter outcomes incomplete")
    for key in API_KEYS:
        require(0 <= api["used"][key] <= api["caps"][key]
            and api["remaining"][key] == api["caps"][key] - api["used"][key], "API exact counter reconciliation")
    require(child["budget"]["API_reserved_once"] is True and child["budget"]["refunds"] is False,
            "API reservation/refund disposition")
    require(child.get("scientific_PASS") is False and child.get("native_PASS") is False, "conditional claim boundary")
    exact(child["pending"], ("name", "bytes", "sha256", "identity", "state"), "pending artifact")
    require(child["pending"]["name"] == "pending-interface-base.json" and child["pending"]["state"] == "pending"
        and sha(child["pending"]["sha256"]) and 0 < child["pending"]["bytes"] <= packet["metadata_limits"]["payload_bytes"],
        "pending artifact bound")


class BufferReservation:
    """Conservative simultaneous upper bounds, held until actual parent teardown.

    These reservations do not measure a native allocation and cannot make an
    unqualified getter safe. ROOT must verify each source-bound member, dtype,
    history, owner, return maximum and lifetime, plus kernel enforcement. No
    release is inferred from a Python refcount or a successful local receipt.
    """
    MEMBERS = ("imports_JIT", "bulk_internal_ODE_interface_histories", "decoder_events_and_keyed_copies",
        "signature_arrays_hash_encoding", "retained_native_snapshot", "snapshot_anchors_and_solver_caches",
        "API_wrappers_returns_and_repeated_emissions", "detached_payload_and_metadata_IO")

    def __init__(self, plan, limits):
        exact(plan, self.MEMBERS, "complete buffer/member graph")
        total_bytes = total_buffers = 0
        for name, row in plan.items():
            exact(row, ("numeric_bytes", "numeric_buffers", "members_sha256", "lifetime_sha256"), "buffer ownership row")
            total_bytes += uint(row["numeric_bytes"], "numeric live bytes")
            total_buffers += uint(row["numeric_buffers"], "numeric live buffers")
            require(sha(row["members_sha256"]) and sha(row["lifetime_sha256"]), "ROOT source/member/lifetime bindings")
        require(0 < total_bytes <= limits["numeric_live_bytes"]
            and 0 < total_buffers <= limits["numeric_buffers"], "simultaneous numeric storage/buffer STOP")
        self.bytes, self.buffers = total_bytes, total_buffers
        self.plan_sha256 = digest(plan)

    def receipt(self):
        return {"numeric_bytes_reserved": self.bytes, "numeric_buffers_reserved": self.buffers,
            "plan_sha256": self.plan_sha256, "lifetime": "HELD_UNTIL_ACTUAL_PARENT_TEARDOWN",
            "actual_peak": "UNKNOWN_ROOT_ENFORCEMENT_REQUIRED", "fit_proof": False}


def api_quote(original, binding, required, packet):
    """Literal accepted-A graph; counts repetitions, signed keys and both encodings.

    This quote is metadata arithmetic, never a native return/lifetime proof.
    ROOT separately qualifies Bscan and every actual native return before entry.
    """
    limits = packet["api_limits"]
    meshes, nodes = original["meshes"], original["nodes"]
    P, E = len(meshes), sum(len(mesh["elements"]) for mesh in meshes)
    N, Ainc = len(nodes), sum(len(node["incidences"]) for node in nodes)
    L = R = Sslot = W = 0
    def slot(old, depth):
        nonlocal Sslot, W
        require(depth <= limits["depth"] + 1 and type(old) is dict, "quote slot depth/type")
        Sslot += 1
        require(Sslot <= packet["api_caps"]["metadata"], "quote slot work ceiling")
        masters = old["masters"]
        require(type(masters) is list and len(masters) <= limits["masters"], "quote master shape")
        for edge in masters:
            W += 1
            slot(edge["slot"], depth + 1)
    for mesh in meshes:
        for element in mesh["elements"]:
            ids = element["connectivity_native_order"]
            L += len(ids)
            R += sum(len(value) for value in element["local_coordinates"])
            for field in ("velocity_x", "velocity_y", "velocity_phi"):
                slots = element["fields"][field]
                require(type(slots) is list and len(slots) == len(ids), "quote field incidence")
                for old in slots:
                    slot(old, 0)
    require(Sslot == 3 * L + W, "recursive incidence count")
    F, H, Tstr = limits["fields"], limits["masters"], limits["string_bytes"]
    Gget = 6 + 5 * P + 5 * E + 27 * L + 6 * W
    Iret = Gget + 5 * L + R + (2 * H - 1) * Sslot + (2 * F - 2) * P
    Bscan = packet["contracts"]["native_returns"]["periodic_scan_nodes"]
    uint(Bscan, "qualified periodic full-scan maximum", (P + 2) * limits["mesh_nodes"])
    Tin = sum(tree_check(value, tokens=packet["metadata_limits"]["tokens"]) for value in (binding, required, original))
    Bin = sum(encoding(value, tokens=packet["metadata_limits"]["tokens"])["bytes"] for value in (binding, required, original))
    B_R1 = encoding(original, pretty=True, tokens=packet["metadata_limits"]["tokens"])["bytes"]
    base_metadata_without_scan = Tin + N + Ainc + 3 * P + 5 * E + L + (P - 2) + 2 + Sslot + W
    native_bytes = 64 * Iret + 2 * Tstr * F * P
    require(Gget <= packet["api_caps"]["getters"] and Iret <= packet["api_caps"]["return_items"]
        and base_metadata_without_scan + Bscan <= packet["api_caps"]["metadata"]
        and Bin + B_R1 + native_bytes <= packet["api_caps"]["bytes"], "literal API quote exceeds STOP caps")
    return {"P": P, "E": E, "L": L, "N": N, "Ainc": Ainc, "R": R, "Sslot": Sslot, "W": W,
        "Gget": Gget, "Iret": Iret, "Bscan_upper_bound": Bscan, "Tin": Tin, "Bin_compact": Bin,
        "B_R1": B_R1, "native_return_bytes": native_bytes,
        "base_metadata_without_scan": base_metadata_without_scan}


def validate_contracts(packet):
    """Require separately named, ROOT-verified predicates before import or input IO."""
    contracts = packet["contracts"]
    shapes = {
        "native_returns": ("periodic_scan_nodes", "scalar_types_sha256", "return_shapes_sha256", "getter_effects_sha256", "exception_bounds_sha256"),
        "alias_lifetime": ("wrapper_identity_sha256", "owner_lifetimes_sha256", "release_exception_paths_sha256", "complete_return_graph_sha256"),
        "C1_all_routes": ("since_construction_routes_sha256", "setter_lifetime_sha256", "native_alias_load_BC_exclusion_sha256"),
        "periodic_closure": ("phase_roots_sha256", "mapped_nodes_copies_sha256", "master_closure_sha256", "actual_scan_sha256"),
        "state_callbacks": ("signature_encoding_sha256", "qualified_lineage_sha256", "callbacks_sha256", "histories_slots_sha256", "m0_AZ_sha256", "snapshot_mesh_closure_sha256"),
        "funding_ownership": ("graph_sha256", "unit_partition_sha256", "native_interfaces", "tracer_collections", "callback_ownership_sha256", "metadata_and_auth_calls_sha256"),
        "kernel_tree_watchdog": ("tree_identity_sha256", "kernel_limits_sha256", "cpuset_physical_core_and_SMT_sha256", "library_threads", "serial_ranks", "swap_bytes", "CPU_seconds", "work_revocation_sha256", "hard_stop_sha256", "watchdog_armed_sha256", "cleanup_authority_sha256", "member_enforcement_sha256"),
        "source_immutability": ("manifest_sha256", "caller_batch_sha256", "readonly_view_sha256", "loader_transitives_sha256", "environment_receipt_sha256", "GenericEigenSolver_constructor_sha256", "Problem_enter_exit_callbacks_sha256", "JIT_callbacks_sha256"),
        "parent_custody": ("paths_members_sha256", "archive_plan_sha256", "checkpoint_plan_sha256", "ACK_plan_sha256", "tail_reconciliation_sha256"),
    }
    for name, keys in shapes.items():
        exact(contracts[name], keys, "ROOT predicate " + name)
        for key, value in contracts[name].items():
            if key.endswith("_sha256"):
                require(sha(value), "ROOT separately bound predicate hash")
            else:
                uint(value, "ROOT finite predicate maximum")
    scan = contracts["native_returns"]["periodic_scan_nodes"]
    require(0 < scan <= (packet["api_limits"]["paths"] + 2) * packet["api_limits"]["mesh_nodes"], "periodic full-scan bound")
    funding = contracts["funding_ownership"]
    require(funding["graph_sha256"] == digest(packet["operation_costs"]), "complete funding graph binding")
    I, T = funding["native_interfaces"], funding["tracer_collections"]
    require(2 <= I <= 128 and T <= 128
        and 15 + 4 * I + T <= packet["helper_caps"]["work"]["coverage_calls"]
        and 7 + 3 * I + T <= packet["helper_caps"]["cleanup"]["coverage_calls"], "complete conditional coverage formula")
    require(contracts["source_immutability"]["manifest_sha256"] == packet["sources"]["manifest_ref"]["sha256"],
            "transitive manifest artifact binding")
    kernel = contracts["kernel_tree_watchdog"]
    require(kernel["library_threads"] == kernel["serial_ranks"] == 1 and kernel["swap_bytes"] == 0
        and kernel["CPU_seconds"] == 1200, "kernel whole-tree finite limits")
