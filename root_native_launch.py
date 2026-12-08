"""PRIVATE conditional M25 transport. No admission, funding or scientific PASS.

Only a trusted outer ROOT guard may supply this program's fixed argv and plan
pin. See CONTRACT.md. The delivered plan is NULL/STOP. Do not run this candidate
before ROOT's coherent source review, independent funding and new admission.
"""
# Review context is data in ROOT-M25-REVIEW-CONTEXT-R3.json under this worktree's Git directory.
from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
import select
import signal
import stat
import struct
import sys
import time

PROJECT = "bretherton-drops-bubbles-fem-stone"
SESSION = "7ced95bc-bf1a-4fdb-85b1-2613c471bba6"
NSEC = 1_000_000_000
MAX_TEXT = 1_048_576
MAX_PLAN = 524_288
MAX_FRAME = 2 * MAX_TEXT + 65_536
MAX_RECEIPT = 65_536
MAX_IO_CALLS = 16_384
PINS = {
    "base_caller": "9176ff6fd599116cf31ca856172d8de6026c67a06c0d19c0425404f27522edb1",
    "bootstrap": "aa06d5bb7b80ee8e798e7de791db81d472db7516e1ec2db5455a9dbcffc14d1e",
    "root_authority": "27de314f5542bb92b9de298eeb43f84d2d270f3b83343e3ca8b9fbcd684a4552",
}
SOURCE_NAMES = ("launcher", "bootstrap", "base_caller", "root_authority")
REFUSAL = b'{"schema":"stone-M25-launch-refusal/v1","status":"STOP","completion":"UNKNOWN","native_PASS":false,"scientific_PASS":false}\n'
HEADER = struct.Struct("!8sIII32s32s32s")
MAGIC = b"M25ROOT1"
ROLES = ("capability", "source", "state", "map", "time_frame", "alias_return",
         "c1_periodic", "enforcement", "whole_funding", "custody", "source_adoption")
THREAD_ENV = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS",
              "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS",
              "CMAKE_BUILD_PARALLEL_LEVEL")
CONTROL_REFS = ("native_admission", "source_adoption", "native_contracts",
                "funding", "cleanup_authority", "systemd_watchdog", "timeout_watchdog",
                "reservation", "member_enforcement", "tail_funding")
METRICS = ("open", "read", "write", "fsync", "hash_bytes", "read_bytes", "write_bytes",
           "encode_bytes", "parse_bytes", "source_bytes", "proc_observe", "poll", "fork", "wait4")
# These are ceilings per owner, never an estimate of fit or an issued allowance.
CEILINGS = dict(open=8192, read=16384, write=16384, fsync=32,
    hash_bytes=67_108_864, read_bytes=33_554_432, write_bytes=2_228_224,
    encode_bytes=16_777_216, parse_bytes=8_388_608, source_bytes=4_194_304,
    proc_observe=16, poll=16384, fork=1, wait4=4)
TAIL_CEILINGS = dict(open=1024, read=2048, write=1024, fsync=16,
    hash_bytes=8_388_608, read_bytes=8_388_608, write_bytes=196_608,
    encode_bytes=2_097_152, parse_bytes=262_144, source_bytes=4_194_304,
    proc_observe=0, poll=0, fork=0, wait4=4)
LAUNCH_CAPS = {"parent_prefix": CEILINGS, "child_prefix": CEILINGS,
               "parent_tail": TAIL_CEILINGS, "child_tail": TAIL_CEILINGS}


class Stop(BaseException):
    """Fixed local refusal; never formats a foreign exception."""


def need(condition):
    if not condition:
        raise Stop()


def keys(value, names):
    need(type(value) is dict and set(value) == set(names))
    return value


def uint(value, maximum=(1 << 63) - 1):
    need(type(value) is int and 0 <= value <= maximum)
    return value


def is_sha(value):
    return type(value) is str and len(value) == 64 and all(x in "0123456789abcdef" for x in value)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def path(value):
    need(type(value) is str and 0 < len(value) <= 4096 and value.startswith("/")
         and "\0" not in value and value == os.path.normpath(value) and not value.startswith("//"))
    return value


def ident(info):
    return [info.st_dev, info.st_ino, info.st_uid, stat.S_IMODE(info.st_mode)]


class Meter:
    """Python-call counters, including attempts before entry; no refund/reset."""
    def __init__(self, limits=None):
        self.used = dict.fromkeys(METRICS, 0)
        self.outcomes = {name: dict(attempted=0, completed=0, failed=0) for name in METRICS}
        self.limits = dict(CEILINGS if limits is None else limits)

    def debit(self, name, amount=1):
        uint(amount)
        need(amount <= self.limits[name] - self.used[name])
        self.used[name] += amount

    def call(self, name, function, *args, **kwargs):
        self.debit(name)
        row = self.outcomes[name]
        row["attempted"] += 1
        try:
            result = function(*args, **kwargs)
        except BaseException:
            row["failed"] += 1
            raise
        row["completed"] += 1
        return result

    def receipt(self):
        return {"reserved_maxima": dict(self.limits), "debited": dict(self.used),
            "Python_calls": {name: {**row,
                "unfinished_UNKNOWN": row["attempted"] - row["completed"] - row["failed"]}
                for name, row in self.outcomes.items()},
            "kernel_retries_and_authority_internals": "UNOBSERVED", "refunds": False,
            "receipt_emission_and_descriptor_close_tail": "ROOT_RECONCILIATION_REQUIRED",
            "fit_proof": False}


METER = Meter()


def private_creation_mode():
    """Private job-local creation policy, inherited by the sole native child."""
    return os.umask(0o077)


def open_path(filename, flags=os.O_RDONLY):
    parts = path(filename).split("/")[1:]
    need(parts and all(part not in ("", ".", "..") for part in parts))
    fd = METER.call("open", os.open, "/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in parts[:-1]:
            nxt = METER.call("open", os.open, part,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
            os.close(fd)
            fd = nxt
        return METER.call("open", os.open, parts[-1],
            flags | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=fd)
    finally:
        os.close(fd)


def read_fd(fd, maximum, *, virtual=False):
    uint(maximum, MAX_TEXT)
    before = os.fstat(fd)
    need(stat.S_ISREG(before.st_mode))
    if not virtual:
        need(0 < before.st_size <= maximum and before.st_uid == os.getuid()
             and stat.S_IMODE(before.st_mode) == 0o600 and before.st_nlink == 1)
    out = bytearray()
    while len(out) <= maximum:
        piece = METER.call("read", os.read, fd, min(8192, maximum + 1 - len(out)))
        METER.debit("read_bytes", len(piece))
        if not piece:
            break
        out.extend(piece)
    need(len(out) <= maximum)
    if not virtual:
        after = os.fstat(fd)
        need((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
             == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns)
             and len(out) == before.st_size)
    return bytes(out)


def read_path(filename, maximum=MAX_TEXT, *, virtual=False):
    fd = open_path(filename)
    try:
        return read_fd(fd, maximum, virtual=virtual)
    finally:
        os.close(fd)


def checked_hash(raw):
    METER.debit("hash_bytes", len(raw))
    return sha(raw)


def tree(value, depth=0, count=None):
    if count is None:
        count = [0]
    count[0] += 1
    need(depth <= 32 and count[0] <= 65536)
    if type(value) is dict:
        need(len(value) <= 16384)
        for key, item in value.items():
            need(type(key) is str)
            tree(key, depth + 1, count)
            tree(item, depth + 1, count)
    elif type(value) is list:
        need(len(value) <= 16384)
        for item in value:
            tree(item, depth + 1, count)
    elif type(value) is str:
        need(len(value) <= 8192 and len(value.encode("utf8")) <= 8192)
    elif type(value) is int:
        need(-(1 << 63) <= value < (1 << 63))
    elif type(value) is float:
        need(math.isfinite(value))
    else:
        need(value is None or type(value) is bool)


def lexical(raw, maximum):
    """Bound lexical work, strings, atoms, depth, lines and tokens BEFORE loads."""
    need(type(raw) is bytes and 0 < len(raw) <= maximum)
    level = tokens = column = lines = width = atom = 0
    quoted = escaped = False
    for byte in raw:
        column += 1
        need(column <= 16384)
        if byte == 10:
            lines += 1
            column = 0
            need(lines <= 8192)
        if quoted:
            width += 1
            need(width <= 8192)
            if escaped:
                escaped = False
            elif byte == 92:
                escaped = True
            elif byte == 34:
                quoted = False
            continue
        if byte == 34:
            quoted, width, atom = True, 0, 0
            tokens += 1
        elif byte in (91, 123):
            level += 1
            tokens += 1
            atom = 0
            need(level <= 32)
        elif byte in (93, 125):
            level -= 1
            tokens += 1
            atom = 0
            need(level >= 0)
        elif byte in (44, 58, 9, 10, 13, 32):
            atom = 0
            tokens += byte in (44, 58)
        else:
            if atom == 0:
                tokens += 1
            atom += 1
            need(atom <= 32)
        need(tokens <= 65536)
    need(not quoted and level == 0)


def decode(raw, maximum=MAX_TEXT):
    lexical(raw, maximum)
    METER.debit("parse_bytes", len(raw))
    def pairs(items):
        result = {}
        for key, item in items:
            need(key not in result)
            result[key] = item
        return result
    def constant(_):
        raise Stop()
    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    tree(result)
    return result


def encode(value, maximum=MAX_TEXT, pretty=False):
    tree(value)
    encoder = json.JSONEncoder(sort_keys=True, ensure_ascii=True, allow_nan=False,
        **({"indent": 2} if pretty else {"separators": (",", ":")}))
    # First walk bounds allocation; second walk is also paid, never a self-hash.
    size = 1 if pretty else 0
    for piece in encoder.iterencode(value):
        size += len(piece)
        METER.debit("encode_bytes", len(piece))
        need(size <= maximum)
    raw = (encoder.encode(value) + ("\n" if pretty else "")).encode("ascii")
    METER.debit("encode_bytes", len(raw))
    need(len(raw) == size)
    return raw


def digest(value):
    return checked_hash(encode(value))


def same(left, right):
    """Exact scalar/container types: JSON booleans cannot stand in for integers."""
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return set(left) == set(right) and all(same(left[k], right[k]) for k in left)
    if type(left) is list:
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    return left == right


def no_nulls(value, location=()):
    dynamic = {("request", "parent", "child_pid"),
        ("request", "parent", "child_start_identity"), ("permit", "child_pid")}
    if location in dynamic:
        need(value is None)
    elif type(value) is dict:
        for key, item in value.items():
            no_nulls(item, location + (key,))
    elif type(value) is list:
        for i, item in enumerate(value):
            no_nulls(item, location + (i,))
    else:
        need(value is not None)


class Directory:
    def __init__(self, declaration):
        keys(declaration, ("path", "identity"))
        self.path, self.identity = path(declaration["path"]), declaration["identity"]
        need(type(self.identity) is list and len(self.identity) == 4)
        self.fd = open_path(self.path, os.O_RDONLY | os.O_DIRECTORY)
        self.verify()

    def verify(self):
        info = os.fstat(self.fd)
        need(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid()
             and stat.S_IMODE(info.st_mode) == 0o700 and ident(info) == self.identity)
        probe = open_path(self.path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            need(ident(os.fstat(probe)) == self.identity)
        finally:
            os.close(probe)

    def write(self, name, raw):
        need(type(name) is str and name in {"parent-transport.json", "child-transport.json",
            "child-root-authority.json", "launcher-STOP-parent.json", "launcher-STOP-child.json"})
        need(type(raw) is bytes and 0 < len(raw) <= MAX_RECEIPT)
        self.verify()
        fd = METER.call("open", os.open, name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o600, dir_fd=self.fd)
        try:
            info = os.fstat(fd)
            need(stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
                 and info.st_uid == os.getuid() and info.st_nlink == 1)
            offset = 0
            while offset < len(raw):
                count = METER.call("write", os.write, fd, memoryview(raw)[offset:])
                need(count > 0)
                METER.debit("write_bytes", count)
                offset += count
            METER.call("fsync", os.fsync, fd)
        finally:
            os.close(fd)
        METER.call("fsync", os.fsync, self.fd)
        self.verify()
        return {"path": self.path + "/" + name, "bytes": len(raw), "sha256": checked_hash(raw)}

    def close(self):
        os.close(self.fd)


def reference(record, maximum=MAX_TEXT):
    keys(record, ("path", "sha256", "bytes"))
    need(is_sha(record["sha256"]) and 0 < uint(record["bytes"], maximum))
    raw = read_path(record["path"], record["bytes"])
    need(len(raw) == record["bytes"] and checked_hash(raw) == record["sha256"])
    return raw


def kernel_text(filename):
    return read_path(filename, 4096, virtual=True).decode("ascii").strip()


def clock_check(clocks, lane="work"):
    keys(clocks, ("activation_utc_ns", "activation_monotonic_ns", "work_stop_utc_ns",
        "native_hard_stop_utc_ns", "custody_stop_utc_ns", "control_stop_utc_ns", "max_drift_ns"))
    for value in clocks.values():
        uint(value)
    need(0 < clocks["max_drift_ns"] <= NSEC)
    for name, seconds in (("work_stop_utc_ns", 900), ("native_hard_stop_utc_ns", 1200),
                           ("custody_stop_utc_ns", 1800), ("control_stop_utc_ns", 2400)):
        need(clocks[name] == clocks["activation_utc_ns"] + seconds * NSEC)
    utc, mono = time.time_ns(), time.monotonic_ns()
    elapsed = mono - clocks["activation_monotonic_ns"]
    deadline = clocks[{"work": "work_stop_utc_ns", "cleanup": "native_hard_stop_utc_ns",
        "custody": "custody_stop_utc_ns", "control": "control_stop_utc_ns"}[lane]]
    need(elapsed >= 0 and abs(utc - clocks["activation_utc_ns"] - elapsed) <= clocks["max_drift_ns"]
         and utc < deadline and elapsed < deadline - clocks["activation_utc_ns"])


class Process:
    """Retained Linux proc directory AND pidfd; never resolves a signal target."""
    def __init__(self, pid, boot_id):
        need(0 < uint(pid, 1 << 30))
        self.pid, self.boot_id = pid, boot_id
        self.pidfd = METER.call("open", os.pidfd_open, pid, 0)
        self.fd = open_path("/proc/" + str(pid), os.O_RDONLY | os.O_DIRECTORY)
        self.start = self.snapshot()["start_ticks"]

    def at(self, name, maximum):
        fd = METER.call("open", os.open, name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=self.fd)
        try:
            return read_fd(fd, maximum, virtual=True)
        finally:
            os.close(fd)

    def snapshot(self):
        METER.debit("proc_observe")
        raw = self.at("stat", 4096).decode("ascii")
        end = raw.rfind(")")
        need(end > 1 and raw[:raw.find(" ")] == str(self.pid))
        fields = raw[end + 2:].split()
        need(len(fields) >= 20)
        start, ppid = int(fields[19]), int(fields[1])
        if hasattr(self, "start"):
            need(start == self.start)
        status = self.at("status", 4096).decode("ascii")
        uid_lines = [line for line in status.splitlines() if line.startswith("Uid:")]
        need(len(uid_lines) == 1 and [int(x) for x in uid_lines[0].split()[1:]] == [os.getuid()] * 4)
        groups = self.at("cgroup", 4096).decode("ascii").strip().splitlines()
        need(len(groups) == 1 and groups[0].startswith("0::/"))
        # These are intentional procfs magic-link observations, never source loaders.
        cwd = os.readlink("cwd", dir_fd=self.fd)
        cwd_fd = METER.call("open", os.open, "cwd", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC, dir_fd=self.fd)
        try:
            cwd_identity = ident(os.fstat(cwd_fd))
        finally:
            os.close(cwd_fd)
        return {"pid": self.pid, "ppid": ppid, "start_ticks": start, "boot_id": self.boot_id,
            "uid": os.getuid(), "cwd": path(cwd), "cwd_identity": cwd_identity,
            "cgroup": groups[0][3:], "affinity": sorted(os.sched_getaffinity(self.pid))}

    def alive(self):
        poller = select.poll()
        poller.register(self.pidfd, select.POLLIN)
        return not METER.call("poll", poller.poll, 0)

    def close(self):
        os.close(self.fd)
        os.close(self.pidfd)


def kernel(plan):
    p, request = plan["permit"]["kernel"], plan["request"]
    keys(p, ("host", "cpus", "membership", "memory_max", "cpu_max", "tasks_max"))
    need(os.uname().nodename == p["host"] == request["resources"]["host"]
         and same(sorted(os.sched_getaffinity(0)), p["cpus"])
         and same(p["cpus"], request["resources"]["cpus"])
         and p["memory_max"] == request["resources"]["memory_bytes"]
         and 0 < uint(p["memory_max"], 34_359_738_368)
         and p["cpu_max"] == "100000 100000" and 1 <= uint(p["tasks_max"], 128))
    member = path(p["membership"])
    need(member != "/" and kernel_text("/proc/" + str(os.getpid()) + "/cgroup") == "0::" + member)
    root = "/sys/fs/cgroup" + member
    fd = open_path(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        need(ident(os.fstat(fd)) == plan["control"]["cgroup_identity"])
    finally:
        os.close(fd)
    for name, expected in (("memory.max", str(p["memory_max"])), ("memory.swap.max", "0"),
                            ("cpu.max", p["cpu_max"]), ("pids.max", str(p["tasks_max"]))):
        need(kernel_text(root + "/" + name) == expected)
    cpus = kernel_text(root + "/cpuset.cpus.effective")
    observed = []
    for token in cpus.split(","):
        ends = token.split("-")
        need(len(ends) in (1, 2))
        lo, hi = int(ends[0]), int(ends[-1])
        need(0 <= lo <= hi and hi - lo < 8)
        observed.extend(range(lo, hi + 1))
    need(observed == p["cpus"])
    usage = dict(line.split() for line in kernel_text(root + "/cpu.stat").splitlines())
    need(0 <= int(usage["usage_usec"]) <= 1_200_000_000)
    need(all(os.environ.get(name) == "1" for name in THREAD_ENV))
    need(os.environ.get("MAKEFLAGS") == "-j1")
    return {"membership": member, "cgroup_identity": plan["control"]["cgroup_identity"],
        "cpus": observed, "cpu_usage_usec": int(usage["usage_usec"]),
        "external_watchdog": "ROOT_PINNED_RECEIPTS_REQUIRED_NOT_CREATED_HERE"}


def source_args(argv):
    need(len(argv) == 16 and argv[1] == "--plan")
    plan_path, plan_sha = path(argv[2]), argv[3]
    need(is_sha(plan_sha))
    pins = {}
    for offset, name, flag in ((4, "launcher", "--launcher"), (7, "bootstrap", "--bootstrap"),
                               (10, "base_caller", "--library"), (13, "root_authority", "--authority")):
        need(argv[offset] == flag and is_sha(argv[offset + 2]))
        pins[name] = {"path": path(argv[offset + 1]), "sha256": argv[offset + 2]}
        if name in PINS:
            need(pins[name]["sha256"] == PINS[name])
    need(pins["launcher"]["path"] == os.path.abspath(__file__))
    return plan_path, plan_sha, pins


class Sources:
    def __init__(self, declaration, pins):
        self.root, self.pins = Directory(declaration), pins
        self.fds, self.identities, self.loaded = {}, {}, {}
        for name in SOURCE_NAMES:
            filename = "root_native_launch.py" if name == "launcher" else name + ".py"
            need(pins[name]["path"] == self.root.path + "/" + filename)
            fd = METER.call("open", os.open, filename, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=self.root.fd)
            self.fds[name], self.identities[name] = fd, ident(os.fstat(fd))
        need(len({tuple(row[:2]) for row in self.identities.values()}) == 4)
        self.check()

    def raw(self, name):
        self.root.verify()
        fd = self.fds[name]
        need(ident(os.fstat(fd)) == self.identities[name])
        probe = open_path(self.pins[name]["path"])
        try:
            need(ident(os.fstat(probe)) == self.identities[name])
        finally:
            os.close(probe)
        os.lseek(fd, 0, os.SEEK_SET)
        raw = read_fd(fd, MAX_TEXT)
        METER.debit("source_bytes", len(raw))
        need(checked_hash(raw) == self.pins[name]["sha256"])
        return raw

    def check(self):
        for name in SOURCE_NAMES:
            self.raw(name)
        for name, module in self.loaded.items():
            need(sys.modules.get(name) is module and module.__file__ == self.pins[name]["path"]
                 and module.__spec__.name == name and module.__spec__.origin == module.__file__)
        if self.loaded:
            a, b, r = (self.loaded[name] for name in ("base_caller", "bootstrap", "root_authority"))
            need(r.caller is a and r.RootAuthority.__call__.__globals__["caller"] is a
                 and a.child_entry.__globals__ is a.__dict__ and b.entry.__globals__ is b.__dict__)

    def load(self):
        need(not any(name in sys.modules for name in ("base_caller", "bootstrap", "root_authority")))
        need(not any(name.split(".")[0] in {"numpy", "scipy", "pyoomph", "runners", "problems"}
                     or name.startswith("_stone_m25_accepted") for name in sys.modules))
        for name in ("base_caller", "bootstrap", "root_authority"):
            raw = self.raw(name)
            spec = importlib.util.spec_from_file_location(name, self.pins[name]["path"])
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            exec(compile(raw, module.__file__, "exec", dont_inherit=True), module.__dict__)
            self.loaded[name] = module
        self.check()
        return self.loaded["base_caller"], self.loaded["bootstrap"], self.loaded["root_authority"]

    def close(self):
        for fd in self.fds.values():
            os.close(fd)
        self.root.close()


def allowance_subject(request):
    return {key: request[key] for key in ("attempt_id", "helper_caps", "hidden_caps", "api_caps", "journal_limits")} | {
        "operation_costs_sha256": digest(request["operation_costs"])}


def environment_seal():
    """Seal the interpreter environment after ROOT's fixed UTF-8 exec setup.

    ROOT must pass LC_ALL=C.UTF-8 to execve, include service-manager additions
    in the seal, and arrange no environment mutation between sealing and exec.
    The explicit locale prevents CPython from adding a locale-coercion key.
    Only names and a combined digest are persisted, never credential values.
    """
    environment = dict(os.environ)
    need(environment.get("LC_ALL") == "C.UTF-8")
    return {"keys": sorted(environment), "sha256": digest(environment)}


def validate_plan(plan, pins):
    keys(plan, ("schema", "status", "project", "session", "latch_generation", "attempt_id",
        "parent_identity", "source_root", "sources", "interpreter", "stdlib_path", "request", "permit",
        "prepaid_parent", "control", "launcher_caps", "authority_partitions", "environment_seal"))
    need(plan["schema"] == "stone-M25-ROOT-fixed-launch-plan/v1"
         and plan["status"] == "ROOT_ISSUED_FIXED_ONE_CHILD"
         and plan["project"] == PROJECT and plan["session"] == SESSION and plan["latch_generation"] == 2)
    no_nulls(plan)
    need(plan["sources"] == pins and type(plan["attempt_id"]) is str and 1 <= len(plan["attempt_id"]) <= 96)
    need(same(plan["launcher_caps"], LAUNCH_CAPS))
    keys(plan["environment_seal"], ("keys", "sha256"))
    need(plan["environment_seal"] == environment_seal())
    keys(plan["interpreter"], ("executable", "resolved_executable", "version", "hexversion", "environment_receipt"))
    need(sys.flags.isolated == 1 and sys.flags.no_site == 1 and sys.dont_write_bytecode
         and sys.meta_path == [importlib.machinery.BuiltinImporter,
                              importlib.machinery.FrozenImporter, importlib.machinery.PathFinder]
         and sys.executable == plan["interpreter"]["executable"]
         and os.readlink("/proc/self/exe") == plan["interpreter"]["resolved_executable"]
         and sys.version == plan["interpreter"]["version"] and sys.hexversion == plan["interpreter"]["hexversion"]
         and sys.path == plan["stdlib_path"] and len(sys.path) <= 16
         and all(type(p) is str and p.startswith("/") and "site-packages" not in p
                 and "dist-packages" not in p for p in sys.path))
    keys(plan["control"], ("clocks_sha256", "cgroup_identity", "refs", "watchdog_processes"))
    keys(plan["control"]["refs"], CONTROL_REFS)
    need(type(plan["control"]["watchdog_processes"]) is list
         and 1 <= len(plan["control"]["watchdog_processes"]) <= 2)
    r, p = plan["request"], plan["permit"]
    need(r["schema"] == "stone-M25-one-base-request/v1" and r["status"] == "REQUEST"
         and r["attempt_id"] == p["attempt_id"] == plan["attempt_id"]
         and p["schema"] == "stone-M25-ROOT-issued-child-permit/v1"
         and p["project"] == PROJECT and p["session"] == SESSION and p["latch_generation"] == 2)
    keys(r["parent"], ("child_pid", "child_start_identity", "whole_claim_receipt_sha256"))
    need(r["parent"]["child_pid"] is None and r["parent"]["child_start_identity"] is None and p["child_pid"] is None)
    need(r["evidence"] == p["roles"] and set(p["roles"]) == set(ROLES)
         and set(p["contract_subjects"]) == set(ROLES) and all(is_sha(x) for x in p["contract_subjects"].values())
         and p["portable_signature_sha256"] == r["candidate"]["stationary_signature_sha256"]
         and p["map_binding"] == r["map_binding"] and p["time_frame"] == r["time_frame"])
    keys(plan["authority_partitions"], ("work", "cleanup", "custody"))
    for value in plan["authority_partitions"].values():
        need(0 < uint(value, 32768))
    need(sum(plan["authority_partitions"].values()) <= uint(p["authority_calls_max"], 32768))
    clock_check(r["clocks"])
    need(plan["control"]["clocks_sha256"] == digest(r["clocks"]))
    keys(p["claim"], ("path", "body", "sha256"))
    body = p["claim"]["body"]
    keys(body, ("schema", "attempt_id", "session", "latch_generation", "whole_allowance_subject_sha256",
        "sources_sha256", "clocks_sha256", "launch_sources_sha256", "prepaid_parent", "prepaid_bootstrap", "control_sha256"))
    need(body == {"schema": "stone-M25-ROOT-whole-claim-body/v1", "attempt_id": plan["attempt_id"],
        "session": SESSION, "latch_generation": 2,
        "whole_allowance_subject_sha256": digest(allowance_subject(r)), "sources_sha256": digest(r["sources"]),
        "clocks_sha256": digest(r["clocks"]), "launch_sources_sha256": digest(pins),
        "prepaid_parent": plan["prepaid_parent"], "prepaid_bootstrap": p["prepaid_bootstrap"],
        "control_sha256": digest(plan["control"])})
    need(checked_hash(encode(body, pretty=True)) == p["claim"]["sha256"] == r["parent"]["whole_claim_receipt_sha256"])
    # Deliberately no full request/permit hash or actual PID inside the claim body.
    path(p["claim"]["path"])
    need(os.path.dirname(p["claim"]["path"]) == r["directories"]["custody"]["path"]
         and os.path.basename(p["claim"]["path"]) == "claim.whole.json")
    for ref in [plan["interpreter"]["environment_receipt"], *plan["control"]["refs"].values()]:
        reference(ref)
    return r, p


def verify_prepaid(plan, parent):
    receipt = decode(reference(plan["prepaid_parent"]))
    keys(receipt, ("schema", "owner", "attempt_id", "session", "latch_generation", "issued_utc_ns",
        "issued_boottime_ns", "clocks_sha256", "launch_sources_sha256", "caps", "protected_tail_members"))
    need(receipt["schema"] == "stone-M25-ROOT-prepaid-parent-launch/v1" and receipt["owner"] == "ROOT"
         and receipt["attempt_id"] == plan["attempt_id"] and receipt["session"] == SESSION
         and receipt["latch_generation"] == 2 and same(receipt["caps"], plan["launcher_caps"])
         and receipt["clocks_sha256"] == digest(plan["request"]["clocks"])
         and receipt["launch_sources_sha256"] == digest(plan["sources"])
         and receipt["protected_tail_members"] == 5)
    birth_lower = parent["start_ticks"] * NSEC // os.sysconf("SC_CLK_TCK")
    need(0 < uint(receipt["issued_boottime_ns"]) <= birth_lower
         and 0 < uint(receipt["issued_utc_ns"]) <= time.time_ns())
    prefix = decode(reference(plan["permit"]["prepaid_bootstrap"]))
    need(prefix["schema"] == "stone-M25-ROOT-prepaid-bootstrap/v1"
         and prefix["attempt_id"] == plan["attempt_id"] and prefix["session"] == SESSION
         and prefix["latch_generation"] == 2 and prefix["owner"] == "ROOT-launcher-before-child-entry")
    keys(prefix["caps"], ("state_read_calls", "source_read_bytes", "metadata_read_bytes", "metadata_traffic_bytes", "CPU_seconds"))
    need(prefix["caps"]["state_read_calls"] == 6)
    for key, cap in (("source_read_bytes", MAX_TEXT), ("metadata_read_bytes", 16_777_216),
                     ("metadata_traffic_bytes", 67_108_864), ("CPU_seconds", 20)):
        need(0 < uint(prefix["caps"][key], cap))
    # Existence plus the independently guarded plan pin is the trust boundary;
    # timestamps and JSON declarations alone never issue the reservation.


def watchdogs(plan, boot_id):
    handles = []
    for row in plan["control"]["watchdog_processes"]:
        keys(row, ("identity", "cmdline_sha256", "executable"))
        handle = Process(row["identity"]["pid"], boot_id)
        handles.append(handle)
        need(handle.alive() and same(handle.snapshot(), row["identity"])
             and checked_hash(handle.at("cmdline", 16384)) == row["cmdline_sha256"]
             and os.readlink("exe", dir_fd=handle.fd) == row["executable"])
    return handles


def pipe_identity(fd):
    info = os.fstat(fd)
    need(stat.S_ISFIFO(info.st_mode) and info.st_uid == os.getuid())
    return [info.st_dev, info.st_ino, info.st_uid]


def pipe_io(fd, *, amount=None, raw=None, clocks, parent_stop=None):
    need((amount is None) != (raw is None))
    writing = raw is not None
    length = len(raw) if writing else uint(amount, MAX_FRAME)
    need(length <= MAX_FRAME)
    result, done = bytearray(), 0
    for _ in range(MAX_IO_CALLS):
        clock_check(clocks)
        need(parent_stop is None or not parent_stop[0])
        poller = select.poll()
        poller.register(fd, select.POLLOUT if writing else select.POLLIN)
        events = METER.call("poll", poller.poll, 200)
        if not events:
            continue
        if writing:
            try:
                count = METER.call("write", os.write, fd, memoryview(raw)[done:done + 8192])
            except BlockingIOError:
                continue
            need(count > 0)
            METER.debit("write_bytes", count)
            done += count
        else:
            try:
                piece = METER.call("read", os.read, fd, min(8192, length - done))
            except BlockingIOError:
                continue
            need(piece)
            METER.debit("read_bytes", len(piece))
            result.extend(piece)
            done += len(piece)
        if done == length:
            return None if writing else bytes(result)
    raise Stop()


def pipe_eof(fd, clocks):
    for _ in range(MAX_IO_CALLS):
        clock_check(clocks)
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        if METER.call("poll", poller.poll, 200):
            try:
                extra = METER.call("read", os.read, fd, 1)
            except BlockingIOError:
                continue
            need(extra == b"")
            return
    raise Stop()


class StageObserver:
    """Forward exact calls/capability/replies to the fixed child-only authority."""
    def __init__(self, authority, caller, partitions, stop_flag):
        self.authority, self.caller = authority, caller
        self.partitions, self.stop_flag = partitions, stop_flag
        self.lane = "work"
        self.calls = {lane: dict(attempted=0, completed=0, failed=0) for lane in partitions}

    def __call__(self, capability, call):
        if capability is not self.authority.capability or type(call) is not self.caller.RootCall:
            raise self.caller.CallNotForwarded("invalid capability/transport type")
        if call.stage in ("gate.cleanup", "gate.custody"):
            if self.lane == "custody" and call.stage == "gate.cleanup":
                raise self.caller.CallNotForwarded("cleanup cannot resume after custody")
            # Protect the gate itself from another forward-work TERM exception.
            self.lane = call.stage[5:]
        if call.stage == "gate.work":
            if self.lane != "work":
                raise self.caller.CallNotForwarded("work cannot resume")
        lane, result = self.lane, None
        row = self.calls[lane]
        if row["attempted"] >= self.partitions[lane]:
            raise self.caller.CallNotForwarded("transport partition exhausted")
        row["attempted"] += 1
        try:
            result = self.authority(capability, call)
        except BaseException:
            row["failed"] += 1
            raise
        row["completed"] += 1
        # Gateway has already advanced its sequence. Forward the final funded
        # work call BEFORE stopping, so cleanup still matches authority.sequence.
        # ROOT must include this one terminating call in its work partition.
        if lane == "work" and (self.stop_flag[0] or row["attempted"] == self.partitions[lane]):
            raise Stop()
        return result  # Preserve the actual RootReply object, with no substitute.

    def signal_lane(self, frame):
        # switch('cleanup') precedes its first gate: inspect only the fixed
        # child's exact code frame to cover that narrow asynchronous interval.
        for _ in range(64):
            if frame is None:
                break
            if frame.f_code is self.caller.child_entry.__code__:
                budget = frame.f_locals.get("budget")
                if type(budget) is self.caller.PhaseBudget and budget.lane in ("cleanup", "custody"):
                    self.lane = budget.lane
                break
            frame = frame.f_back
        return self.lane


def child(pipe_fd, inherited_pipe_identity, parent_handle, parent_identity,
          child_pid, sources, plan, plan_sha, custody, work):
    global METER
    METER = Meter()  # Separate preissued child partition, never reset a spent parent partition.
    authority = observer = None
    stop_flag = [False]
    tail_closed = [False]
    code, phase = 70, "prefix"
    refs = {}
    def on_term(_signum, frame):
        already = stop_flag[0]
        stop_flag[0] = True
        lane = "work" if observer is None else observer.signal_lane(frame)
        if not already and not tail_closed[0] and lane == "work" and sys.exception() is None:
            raise Stop()
    signal.signal(signal.SIGTERM, on_term)
    try:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        need(os.getpid() == child_pid and os.getppid() == parent_identity["pid"]
             and parent_handle.alive() and same(parent_handle.snapshot(), parent_identity)
             and pipe_identity(pipe_fd) == inherited_pipe_identity)
        raw = pipe_io(pipe_fd, amount=HEADER.size, clocks=plan["request"]["clocks"])
        magic, meta_size, req_size, permit_size, meta_hash, req_hash, permit_hash = HEADER.unpack(raw)
        need(magic == MAGIC and 0 < meta_size <= MAX_RECEIPT and 0 < req_size <= MAX_TEXT
             and 0 < permit_size <= MAX_TEXT and meta_size + req_size + permit_size <= MAX_FRAME)
        meta_raw = pipe_io(pipe_fd, amount=meta_size, clocks=plan["request"]["clocks"])
        request_raw = pipe_io(pipe_fd, amount=req_size, clocks=plan["request"]["clocks"])
        permit_raw = pipe_io(pipe_fd, amount=permit_size, clocks=plan["request"]["clocks"])
        need(checked_hash(meta_raw) == meta_hash.hex() and checked_hash(request_raw) == req_hash.hex()
             and checked_hash(permit_raw) == permit_hash.hex())
        pipe_eof(pipe_fd, plan["request"]["clocks"])
        meta = decode(meta_raw, MAX_RECEIPT)
        keys(meta, ("schema", "parent", "child", "child_start_identity", "plan_sha256", "sources", "pipe"))
        need(meta["schema"] == "stone-M25-ROOT-pipe-binding/v1" and same(meta["parent"], parent_identity)
             and meta["plan_sha256"] == plan_sha and meta["sources"] == sources.pins
             and same(meta["pipe"], inherited_pipe_identity) and meta["child_start_identity"] == digest(meta["child"]))
        own = Process(os.getpid(), parent_identity["boot_id"])
        try:
            need(same(own.snapshot(), meta["child"]) and own.snapshot()["ppid"] == parent_identity["pid"])
        finally:
            own.close()
        # Fixed framing consumes exactly three bodies; no filesystem request loader.
        expected_request, expected_permit = materialise(plan, meta["child"])
        need(request_raw == expected_request and permit_raw == expected_permit
             and os.getppid() == parent_identity["pid"] and parent_handle.alive())
        os.close(pipe_fd)
        pipe_fd = -1
        clock_check(plan["request"]["clocks"])
        custody.verify()
        work.verify()
        need(os.getcwd() == work.path)
        kernel(plan)
        caller, bootstrap, root_module = sources.load()
        need(caller.ROLES == ROLES and root_module.caller is caller)
        # Validate complete shape/contracts without input IO; dynamic fields now real.
        packet = caller.validate_packet(caller.parse_json(request_raw))
        caller.validate_contracts(packet)
        need(packet["parent"]["child_pid"] == os.getpid())
        authority = root_module.RootAuthority(permit_raw,
            permit_sha256=permit_hash.hex(), request_sha256=req_hash.hex())
        need(type(authority) is root_module.RootAuthority)
        observer = StageObserver(authority, caller, plan["authority_partitions"], stop_flag)
        sources.check()
        clock_check(packet["clocks"])
        need(not stop_flag[0] and parent_handle.alive())
        phase = "bootstrap_entry"
        result = bootstrap.entry(request_raw, trusted_ROOT_authenticator=observer,
            capability=authority.capability, parent=False)
        need(type(result) is dict and result.get("status") == "CONDITIONAL_PENDING_PARENT"
             and result.get("native_PASS") is False and result.get("scientific_PASS") is False)
        phase, code = "conditional_return", 0
    except BaseException:
        # No repr(), str(), traceback formatter, native introspection or retry.
        code = 70
    finally:
        tail_closed[0] = True  # No asynchronous forward exception in receipt tails.
        prefix_meter = METER
        METER = Meter(TAIL_CEILINGS)  # Distinct, preissued protected tail owner.
        if pipe_fd >= 0:
            os.close(pipe_fd)
        # Keep the TERM handler installed through cleanup and receipt tails.
        if observer is not None:
            observer.lane = "custody"
        try:
            clock_check(plan["request"]["clocks"], "custody")
        except BaseException:
            os._exit(70)
        source_recheck = "UNKNOWN"
        try:
            sources.check()
            source_recheck = "VERIFIED_PINNED_LOCAL_BYTES"
        except BaseException:
            code = 70
        try:
            if authority is not None:
                receipt = authority.receipt()
                receipt["observed_stage_calls"] = observer.calls if observer else {}
                refs["root_child_receipt"] = custody.write("child-root-authority.json", encode(receipt, MAX_RECEIPT, True))
        except BaseException:
            code = 70
        if code != 0:
            try:
                refs["refusal"] = custody.write("launcher-STOP-child.json", REFUSAL)
            except BaseException:
                pass
        try:
            receipt = {"schema": "stone-M25-child-transport/v1", "pid": os.getpid(),
                "parent_pid": parent_identity["pid"], "plan_sha256": plan_sha,
                "phase": phase, "exit_code_intended": code, "stop_requested": stop_flag[0],
                "refs": refs, "source_pins": sources.pins,
                "source_recheck": source_recheck,
                "accounting": {"prefix": prefix_meter.receipt(), "protected_tail": METER.receipt()},
                "native_PASS": False, "scientific_PASS": False,
                "full_tree_teardown": "UNOBSERVED", "custody_ACK": "UNOBSERVED"}
            custody.write("child-transport.json", encode(receipt, MAX_RECEIPT, True))
        except BaseException:
            code = 70
        if authority is not None:
            try:
                authority.close()
            except BaseException:
                code = 70
        # os._exit avoids implicit atexit/native destructor work outside the graph.
        os._exit(code)


def materialise(plan, child_identity):
    # Copy exact admitted builtin templates; only three fixed substitutions.
    request = decode(encode(plan["request"], pretty=True))
    permit = decode(encode(plan["permit"], pretty=True))
    need(request["parent"]["child_pid"] is None and request["parent"]["child_start_identity"] is None
         and permit["child_pid"] is None)
    request["parent"]["child_pid"] = child_identity["pid"]
    request["parent"]["child_start_identity"] = digest(child_identity)
    permit["child_pid"] = child_identity["pid"]
    return encode(request, pretty=True), encode(permit, pretty=True)


def wait_owned(pid):
    # Exact child of this actual OS parent; no subprocess wrapper or PID search.
    for _ in range(4):
        try:
            observed, status, usage = METER.call("wait4", os.wait4, pid, 0)
            need(observed == pid)
            return {"pid": observed, "raw_wait_status": status,
                "exited": os.WIFEXITED(status),
                "exit_code": os.WEXITSTATUS(status) if os.WIFEXITED(status) else None,
                "signal": os.WTERMSIG(status) if os.WIFSIGNALED(status) else None,
                "user_cpu_seconds": usage.ru_utime, "system_cpu_seconds": usage.ru_stime,
                "peak_RSS_Linux_KiB": usage.ru_maxrss}
        except InterruptedError:
            continue
    raise Stop()


def main():
    global METER
    plan = sources = custody = work = parent_handle = child_handle = None
    guards, child_pid, pipe_r, pipe_w = [], None, -1, -1
    parent_stop, observation, child_identity = [False], None, None
    status, plan_sha, refs, pins = "UNKNOWN", None, {}, {}
    kernel_observation = None
    creation_policy = None
    source_recheck = "UNKNOWN"
    signal.signal(signal.SIGTERM, lambda _s, _f: parent_stop.__setitem__(0, True))
    try:
        previous_umask = private_creation_mode()
        creation_policy = {"umask": 0o077, "previous_job_umask": previous_umask}
        plan_path, plan_sha, pins = source_args(sys.argv)
        raw = read_path(plan_path, MAX_PLAN)
        need(checked_hash(raw) == plan_sha)
        plan = decode(raw, MAX_PLAN)
        # This branch precedes source library loading, forks, refs and native inputs.
        need(type(plan) is dict and plan.get("status") == "ROOT_ISSUED_FIXED_ONE_CHILD")
        validate_plan(plan, pins)
        boot_id = kernel_text("/proc/sys/kernel/random/boot_id")
        parent_handle = Process(os.getpid(), boot_id)
        parent_identity = parent_handle.snapshot()
        need(same(parent_identity, plan["parent_identity"]))
        verify_prepaid(plan, parent_identity)
        # Parent metadata allowance is preissued before this interpreter exists;
        # no claim or funding action is performed in this parent.
        work, custody = Directory(plan["request"]["directories"]["work"]), Directory(plan["request"]["directories"]["custody"])
        need(work.path != custody.path and parent_identity["cwd"] == work.path
             and parent_identity["cwd_identity"] == work.identity)
        sources = Sources(plan["source_root"], pins)
        need(len({sources.root.path, work.path, custody.path}) == 3)
        guards = watchdogs(plan, boot_id)
        kernel_observation = kernel(plan)
        clock_check(plan["request"]["clocks"])
        need(not parent_stop[0])
        pipe_r, pipe_w = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)
        pipe_id = pipe_identity(pipe_r)
        need(pipe_identity(pipe_w) == pipe_id)
        old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        need(not old_mask)
        child_pid = METER.call("fork", os.fork)
        if child_pid == 0:
            os.close(pipe_w)
            for handle in guards:
                handle.close()
            child(pipe_r, pipe_id, parent_handle, parent_identity, os.getpid(),
                sources, plan, plan_sha, custody, work)
            os._exit(70)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        os.close(pipe_r)
        pipe_r = -1
        try:
            child_handle = Process(child_pid, boot_id)
            child_identity = child_handle.snapshot()
            need(child_identity["ppid"] == os.getpid() and child_identity["cwd"] == work.path
                 and child_identity["cwd_identity"] == work.identity
                 and child_identity["cgroup"] == parent_identity["cgroup"]
                 and child_identity["affinity"] == parent_identity["affinity"]
                 and parent_handle.snapshot() == parent_identity)
            request_raw, permit_raw = materialise(plan, child_identity)
            meta = {"schema": "stone-M25-ROOT-pipe-binding/v1", "parent": parent_identity,
                "child": child_identity, "child_start_identity": digest(child_identity),
                "plan_sha256": plan_sha, "sources": pins, "pipe": pipe_id}
            meta_raw = encode(meta, MAX_RECEIPT)
            packet = HEADER.pack(MAGIC, len(meta_raw), len(request_raw), len(permit_raw),
                bytes.fromhex(checked_hash(meta_raw)), bytes.fromhex(checked_hash(request_raw)),
                bytes.fromhex(checked_hash(permit_raw)))
            need(child_handle.alive() and all(handle.alive() for handle in guards))
            kernel(plan)
            clock_check(plan["request"]["clocks"])
            for part in (packet, meta_raw, request_raw, permit_raw):
                pipe_io(pipe_w, raw=part, clocks=plan["request"]["clocks"], parent_stop=parent_stop)
            status = "TRANSPORT_SENT_WAIT_REQUIRED"
        finally:
            os.close(pipe_w)
            pipe_w = -1
        observation = wait_owned(child_pid)
        clock_check(plan["request"]["clocks"], "control")
        sources.check()
        source_recheck = "VERIFIED_PINNED_LOCAL_BYTES"
        clock_check(plan["request"]["clocks"], "custody")
        for name in ("child-transport.json", "child-root-authority.json"):
            try:
                custody.verify()
                member_raw = read_path(custody.path + "/" + name, MAX_RECEIPT)
                member = decode(member_raw, MAX_RECEIPT)
                if name == "child-transport.json":
                    need(member["pid"] == child_pid and member["parent_pid"] == os.getpid()
                         and member["plan_sha256"] == plan_sha and member["native_PASS"] is False)
                else:
                    need(member["attempt_id"] == plan["attempt_id"] and member["native_PASS"] is False)
                refs[name] = {"path": custody.path + "/" + name, "bytes": len(member_raw), "sha256": checked_hash(member_raw)}
                custody.verify()
            except BaseException:
                refs[name] = {"observation": "UNKNOWN"}
        # Candidate existence is only an opaque metadata hash observation.
        try:
            custody.verify()
            fd = open_path(custody.path + "/child-candidate.json")
            try:
                candidate_raw = read_fd(fd, MAX_TEXT)
            finally:
                os.close(fd)
            refs["candidate"] = {"path": custody.path + "/child-candidate.json", "bytes": len(candidate_raw),
                                 "sha256": checked_hash(candidate_raw), "qualification": "UNOBSERVED"}
            custody.verify()
        except BaseException:
            refs["candidate"] = {"observation": "UNKNOWN"}
        status = ("MANUAL_ROOT_CLOSEOUT_REQUIRED" if observation["exit_code"] == 0
                  and all("sha256" in refs[name] for name in
                    ("child-transport.json", "child-root-authority.json", "candidate")) else "UNKNOWN")
    except BaseException:
        status = "UNKNOWN"
        if custody is None:
            # One fixed bounded frame to the guard-owned stderr, never an error formatter.
            try:
                os.write(2, REFUSAL)
            except BaseException:
                pass
    finally:
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        prefix_meter = METER
        METER = Meter(TAIL_CEILINGS)
        for fd in (pipe_w, pipe_r):
            if fd >= 0:
                os.close(fd)
        if child_pid is not None and child_pid > 0 and observation is None:
            # Closing the request pipe makes partial framing refuse. No signalling,
            # guess at descendants, retry of the attempt, or watchdog disarming.
            try:
                observation = wait_owned(child_pid)
            except BaseException:
                observation = {"pid": child_pid, "completion": "UNKNOWN"}
        if custody is not None:
            try:
                clock_check(plan["request"]["clocks"], "control")
            except BaseException:
                custody_allowed = False
                status = "UNKNOWN"
            else:
                custody_allowed = True
        else:
            custody_allowed = False
        if custody_allowed:
            if status == "UNKNOWN":
                try:
                    refs["refusal"] = custody.write("launcher-STOP-parent.json", REFUSAL)
                except BaseException:
                    pass
            try:
                receipt = {"schema": "stone-M25-parent-transport/v1", "status": status,
                    "plan_sha256": plan_sha, "actual_parent_pid": os.getpid(),
                    "actual_child_identity": child_identity, "wait4": observation,
                    "stop_requested": parent_stop[0], "refs": refs, "source_pins": pins,
                    "kernel_observation_before_fork": kernel_observation,
                    "private_creation_policy": creation_policy,
                    "source_recheck": source_recheck,
                    "accounting": {"prefix": prefix_meter.receipt(), "protected_tail": METER.receipt()},
                    "native_PASS": False, "scientific_PASS": False,
                    "full_tree_teardown": "UNOBSERVED", "native_descendant_ownership": "UNKNOWN",
                    "archive": "UNOBSERVED", "checkpoint": "UNOBSERVED", "ACK": "UNOBSERVED",
                    "protected_cleanup": "NOT_INFERRED_FROM_EXIT_OR_RECEIPT",
                    "external_guard_and_final_tail": "ROOT_VERIFICATION_REQUIRED"}
                custody.write("parent-transport.json", encode(receipt, MAX_RECEIPT, True))
            except BaseException:
                status = "UNKNOWN"
        for item in [child_handle, parent_handle, *guards, sources, work, custody]:
            if item is not None:
                try:
                    item.close()
                except BaseException:
                    status = "UNKNOWN"
    return 0 if status == "MANUAL_ROOT_CLOSEOUT_REQUIRED" else 70


if __name__ == "__main__":
    raise SystemExit(main())
