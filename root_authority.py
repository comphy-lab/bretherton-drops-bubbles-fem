"""Private ROOT boundary for the single M25 child; no standalone admission.

The reviewed ROOT launcher supplies held permit/request bytes and their pins.
The permit is issued only after ROOT has accepted its substantive evidence.
This adapter checks those bindings, live D1 ownership and the actual child
kernel envelope. It never turns an input's qualified_state flag into authority.
It reads service credentials through the pinned State client, never a latch
bearer, and performs only read-only State calls.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import sys
import time
import urllib.error
import urllib.request

import base_caller as caller

PROJECT = 'bretherton-drops-bubbles-fem-stone'
SESSION = '7ced95bc-bf1a-4fdb-85b1-2613c471bba6'
STATE_CLIENT = '/home/vatsal/.agents/skills/comphy-state/scripts/client.py'
STATE_CLIENT_SHA = '1770df1f9675312dbc2fdf06d2af38d4aff6807e9285524cad82d75a584b97b2'


@contextmanager
def _held_fd(fd):
    """Close a new observation descriptor without replacing a primary failure."""
    try:
        yield fd
    except BaseException:
        try:
            os.close(fd)
        except BaseException:
            pass
        raise
    else:
        os.close(fd)


def read_small(path, maximum=1048576):
    fd = caller.secure_open(path)
    try:
        before = os.fstat(fd)
        caller.require(stat.S_ISREG(before.st_mode) and before.st_size <= maximum,
                       'bounded regular ROOT observation required')
        data = os.read(fd, maximum + 1)
        after = os.fstat(fd)
        caller.require(len(data) == before.st_size and len(data) <= maximum
            and (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
            == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns),
            'ROOT observation changed')
        return data
    finally:
        os.close(fd)


def _bounded_state_client():
    """Specialise only the two readers of the already pinned State client."""
    state = sys.modules['_stone_m25_trusted_state_client']

    class BoundedStateClient(state.StateClient):
        def _credentials(self):
            path = str(self.credentials_path)

            def stamp(info):
                return (info.st_dev, info.st_ino, info.st_uid, info.st_gid,
                        info.st_mode, info.st_nlink, info.st_size,
                        info.st_mtime_ns, info.st_ctime_ns)

            flags = os.O_RDONLY | os.O_NONBLOCK
            with _held_fd(caller.secure_open(path, flags)) as fd:
                before = os.fstat(fd)
                caller.require(stat.S_ISREG(before.st_mode)
                    and before.st_uid == os.getuid()
                    and stat.S_IMODE(before.st_mode) == 0o600
                    and before.st_nlink == 1 and 0 <= before.st_size <= 65536,
                    'bounded State credentials required')
                expected = stamp(before)
                with _held_fd(caller.secure_open(path, flags)) as probe:
                    caller.require(stamp(os.fstat(probe)) == expected,
                                   'State credentials path changed')
                raw = os.read(fd, 65537)
                caller.require(len(raw) == before.st_size and len(raw) <= 65536
                    and stamp(os.fstat(fd)) == expected,
                    'State credentials changed or exceeded byte ceiling')
                with _held_fd(caller.secure_open(path, flags)) as probe:
                    caller.require(stamp(os.fstat(probe)) == expected,
                                   'State credentials path changed')
            value = None
            try:
                value = json.loads(raw.decode('utf-8'))
            except (ValueError, RecursionError):
                pass
            # Raise outside the parse handler: do not retain its document error.
            caller.require(type(value) is dict, 'State credentials JSON object required')
            return value

        def request(self, method, path, body=None, *, idempotency_key=None,
                    cache_key=None, allow_stale=False):
            caller.require(self.url == 'https://state.comphy-lab.org'
                and method == 'GET' and path in (
                    '/v1/capabilities', '/v1/locks/' + PROJECT,
                    '/v1/projects/' + PROJECT)
                and body is None and idempotency_key is None
                and cache_key is None and allow_stale is False,
                'fixed read-only production State request required')
            response, raw, refused = None, None, False
            try:
                request = urllib.request.Request(self.url + path, headers={
                    'accept': 'application/json',
                    'user-agent': 'comphy-state-client/0.1',
                    'cf-access-client-id': self.client_id,
                    'cf-access-client-secret': self.client_secret,
                }, method='GET')
                # Explicit private opener: default TLS, no redirect, proxy,
                # authentication retry or error processor that could drain a body.
                opener = urllib.request.OpenerDirector()
                opener.add_handler(urllib.request.HTTPSHandler())
                response = opener.open(request, timeout=30)
                if not 200 <= response.status < 300:
                    refused = True
                else:
                    raw = response.read(2097153)
            except urllib.error.HTTPError as error:
                try:
                    error.close()
                except Exception:
                    pass
                refused = True
            except Exception:
                refused = True
            finally:
                if response is not None:
                    try:
                        response.close()
                    except Exception:
                        refused = True
            # No remote message/body or chained transport exception is returned.
            caller.require(not refused, 'bounded State transport refused')
            caller.require(type(raw) is bytes and len(raw) <= 2097152,
                           'State response byte ceiling')
            value = None
            try:
                value = json.loads(raw)
            except (ValueError, RecursionError):
                pass
            caller.require(type(value) is dict, 'State response JSON object required')
            return value

    return BoundedStateClient


def live_state():
    """Actual authenticated service reads, without cache or latch-vault access."""
    raw = read_small(STATE_CLIENT)
    caller.require(hashlib.sha256(raw).hexdigest() == STATE_CLIENT_SHA,
                   'trusted State client source changed')
    name = '_stone_m25_trusted_state_client'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, STATE_CLIENT)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            exec(compile(raw, STATE_CLIENT, 'exec', dont_inherit=True), module.__dict__)
        except BaseException:
            # The process is not reusable after any failed authority check.
            raise
    # These three reads never pass cache_key. The explicit unused procfs path
    # cannot create a cache, and no COMPHY_STATE_* value selects authority.
    client = _bounded_state_client()(
        credentials=Path('/home/vatsal/.local/state/comphy-state/credentials.json'),
        use_environment=False,
        cache_root=Path('/proc/' + str(os.getpid()) + '/stone-m25-unused-state-cache'))
    caller.require(client.url == 'https://state.comphy-lab.org',
                   'production State origin required')
    capabilities = client.capabilities()
    lock = client.lock(PROJECT)
    project = client.request('GET', '/v1/projects/' + PROJECT)
    caller.require(capabilities['actor'] == 'kelvin'
        and type(lock) is dict and lock.get('holder') == 'kelvin'
        and lock.get('generation') == 2 and lock.get('state') == 'active'
        and project.get('slug') == PROJECT and project.get('lock_holder') == 'kelvin'
        and project.get('status') == 'active', 'live ROOT actor/project/latch authority differs')
    return {'actor': 'kelvin', 'project': PROJECT, 'generation': 2,
            'lock_state': 'active', 'project_revision': project['revision']}


def kernel_text(path):
    """Procfs/cgroup virtual files do not report their readable byte length."""
    fd = caller.secure_open(path)
    try:
        caller.require(stat.S_ISREG(os.fstat(fd).st_mode), 'regular kernel observation required')
        data = os.read(fd, 4097)
        caller.require(len(data) <= 4096, 'kernel observation byte ceiling')
        return data.decode().strip()
    finally:
        os.close(fd)


def jit_declarations(raw):
    """Bind the complete generated field-table declarations, without loading C.

    ROOT derives the finite name/space/ancestry bounds from retained generated
    source. This fingerprint must match the fresh constructor's source before
    A enters any variable-size field-information getter. Compiler/source/DLL
    linkage and the fixed no-mutation interval remain separate ROOT contracts.
    """
    caller.require(type(raw) is bytes and len(raw) <= 1048576, 'bounded generated C source')
    tokens = ('.fieldnames', '.space_name', '.numfields', 'dominant_space', 'nodal_dim',
              'moving_nodes', 'num_present_continuous_spaces', 'num_present_dg_spaces',
              'present_continuous_spaces[', 'present_dg_spaces[')
    prefixes = ('functable->', 'strcpy(functable->', 'SET_INTERNAL_FIELD_NAME(functable->')
    lines = [line.strip() for line in raw.decode('ascii').splitlines()
             if line.strip().startswith(prefixes) and any(token in line for token in tokens)]
    caller.require(0 < len(lines) <= 4096 and all(len(line) <= 4096 for line in lines),
                   'finite generated field-table declarations')
    return caller.digest(lines)


class RootAuthority:
    """Object capability issued by the trusted ROOT launcher to this child.

    Constructor arguments are ROOT-held bytes and independent launcher pins.
    They cannot be selected by the numerical request or an auth module path.
    Missing permits, incomplete contracts, stale ownership or changed kernel
    enforcement refuse before target imports. Parent custody is deliberately
    outside this child adapter and must use the actual owning ROOT parent.
    """
    def __init__(self, permit_bytes, *, permit_sha256, request_sha256):
        self._revocation_parent_fd = None
        caller.require(type(permit_bytes) is bytes and len(permit_bytes) <= 1048576
            and caller.sha(permit_sha256) and caller.sha(request_sha256)
            and hashlib.sha256(permit_bytes).hexdigest() == permit_sha256,
            'independently pinned ROOT permit required')
        permit = caller.parse_json(permit_bytes)
        caller.exact(permit, ('schema', 'project', 'session', 'latch_generation', 'attempt_id',
            'child_pid', 'roles', 'contract_subjects', 'kernel', 'revocation', 'revocation_parent', 'claim',
            'portable_signature_sha256', 'map_binding', 'time_frame', 'authority_calls_max',
            'prepaid_bootstrap', 'jit_inventory'), 'ROOT permit')
        caller.require(permit['schema'] == 'stone-M25-ROOT-issued-child-permit/v1'
            and permit['project'] == PROJECT and permit['session'] == SESSION
            and permit['latch_generation'] == 2 and permit['child_pid'] == os.getpid(),
            'ROOT permit project/session/actual child differs')
        caller.no_nulls(permit)
        caller.exact(permit['roles'], caller.ROLES, 'ROOT permit evidence roles')
        revocation = caller.path_text(permit['revocation'])
        revocation_name = caller.Custody.name(Path(revocation).name)
        parent = caller.exact(permit['revocation_parent'], ('path', 'identity'),
                              'ROOT revocation parent')
        parent_path = caller.path_text(parent['path'])
        caller.require(parent_path == str(Path(revocation).parent)
            and type(parent['identity']) is list and len(parent['identity']) == 4
            and all(type(value) is int and value >= 0 for value in parent['identity'])
            and parent['identity'][2:] == [1000, 0o700],
            'ROOT revocation parent binding differs')
        prefix_raw = caller.read_record(permit['prepaid_bootstrap'], retain=True)
        prefix = caller.parse_json(prefix_raw)
        caller.require(type(prefix) is dict
            and prefix.get('schema') == 'stone-M25-ROOT-prepaid-bootstrap/v1'
            and prefix.get('attempt_id') == permit['attempt_id']
            and prefix.get('session') == SESSION and prefix.get('latch_generation') == 2
            and prefix.get('owner') == 'ROOT-launcher-before-child-entry'
            and type(prefix.get('caps')) is dict and bool(prefix['caps']),
            'ROOT launcher prefix must already have its own finite reservation')
        caller.exact(prefix['caps'], ('state_read_calls', 'source_read_bytes',
            'metadata_read_bytes', 'metadata_traffic_bytes', 'CPU_seconds'), 'prepaid prefix caps')
        for key, maximum in (('state_read_calls', 6), ('source_read_bytes', 1048576),
                             ('metadata_read_bytes', 16777216), ('metadata_traffic_bytes', 67108864),
                             ('CPU_seconds', 20)):
            caller.require(0 < caller.uint(prefix['caps'][key], 'finite prepaid prefix') <= maximum,
                           'ROOT prefix allowance ceiling')
        caller.require(prefix['caps']['state_read_calls'] == 6,
                       'two live authority checks require six read-only service calls')
        caller.require(0 < caller.uint(permit['authority_calls_max'], 'authority call ceiling') <= 32768,
                       'authority call STOP ceiling')
        self.permit = permit
        self.permit_sha256 = permit_sha256
        self.request_sha256 = request_sha256
        self.capability = object()
        self.sequence = 0
        self.packet = self.clocks = self.last_state = None
        self.roles_checked = set()
        self.claimed = False
        self.receipt_chain = hashlib.sha256(permit_bytes).hexdigest()
        self.observations = []
        self._revocation_name = revocation_name
        self._revocation_parent_path = parent_path
        self._revocation_parent_identity = list(parent['identity'])
        self._revocation_parent_fd = caller.secure_open(parent_path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            self._verify_revocation_parent()
        except BaseException:
            try:
                self.close()
            except BaseException:
                pass
            raise

    def close(self):
        """ROOT calls once in its protected tail; repeated calls do not reclose."""
        fd, self._revocation_parent_fd = self._revocation_parent_fd, None
        if fd is not None:
            os.close(fd)

    def _verify_revocation_parent(self):
        caller.require(self._revocation_parent_fd is not None, 'ROOT authority is closed')
        info = os.fstat(self._revocation_parent_fd)
        caller.require(stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o700
            and info.st_uid == os.getuid() == 1000
            and caller.identity(info) == self._revocation_parent_identity,
            'ROOT retained revocation parent differs')
        with _held_fd(caller.secure_open(self._revocation_parent_path,
                                        os.O_RDONLY | os.O_DIRECTORY)) as probe:
            current = os.fstat(probe)
            caller.require(stat.S_ISDIR(current.st_mode)
                and caller.identity(current) == self._revocation_parent_identity,
                'ROOT revocation parent path was replaced')

    def _check_work_revocation(self):
        self._verify_revocation_parent()
        try:
            os.stat(self._revocation_name, dir_fd=self._revocation_parent_fd,
                    follow_symlinks=False)
        except FileNotFoundError:
            self._verify_revocation_parent()
        except OSError as exc:
            raise caller.Stop('ROOT revocation probe failed') from exc
        else:
            raise caller.Stop('ROOT work revoked')

    def verify_jit(self):
        plan = self.permit['jit_inventory']
        caller.exact(plan, ('directory', 'files', 'field_bound', 'string_bound',
            'parent_depth_bound', 'source_contract_sha256'), 'ROOT generated field inventory')
        work = caller.exact(self.packet['directories']['work'], ('path', 'identity'),
                            'ROOT generated-source work directory')
        work_path = caller.path_text(work['path'])
        caller.require(caller.path_text(plan['directory']) == work_path + '/_ccode'
            and type(plan['files']) is dict and 1 <= len(plan['files']) <= 32
            and 0 < caller.uint(plan['field_bound'], 'field return bound') <= self.packet['api_limits']['fields']
            and 0 < caller.uint(plan['string_bound'], 'field string bound') <= self.packet['api_limits']['string_bytes']
            and 0 < caller.uint(plan['parent_depth_bound'], 'native parent depth') <= 2
            and caller.sha(plan['source_contract_sha256']), 'ROOT finite field-inventory contract')
        for name, expected in plan['files'].items():
            caller.Custody.name(name)
            caller.require(name.endswith('.c') and '/' not in name
                and '\\' not in name and caller.sha(expected), 'generated C member binding')

        def stamp(info):
            return (info.st_dev, info.st_ino, info.st_uid, info.st_mode,
                    info.st_size, info.st_mtime_ns, info.st_ctime_ns)

        def verify_work(fd):
            info = os.fstat(fd)
            caller.require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() == 1000
                and stat.S_IMODE(info.st_mode) == 0o700
                and caller.identity(info) == work['identity'],
                'ROOT private work directory identity differs')

        def inventory(fd):
            members = {}
            os.lseek(fd, 0, os.SEEK_SET)
            with os.scandir(fd) as entries:
                for index, entry in enumerate(entries):
                    caller.require(index < 128, 'ROOT generated directory entry ceiling')
                    caller.Custody.name(entry.name)
                    info = entry.stat(follow_symlinks=False)
                    caller.require(stat.S_ISREG(info.st_mode) and info.st_uid == 1000,
                                   'ROOT generated member must be an owned regular file')
                    caller.require(entry.name not in members, 'duplicate ROOT generated member')
                    members[entry.name] = stamp(info)
            caller.require({name for name in members if name.endswith('.c')} == set(plan['files']),
                           'ROOT generated C member set differs')
            return members

        observed = {}
        with _held_fd(caller.secure_open(work_path, os.O_RDONLY | os.O_DIRECTORY)) as work_fd:
            verify_work(work_fd)
            with _held_fd(os.open('_ccode', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                                  | os.O_CLOEXEC, dir_fd=work_fd)) as directory_fd:
                before = os.fstat(directory_fd)
                caller.require(stat.S_ISDIR(before.st_mode) and before.st_uid == 1000
                    and not (stat.S_IMODE(before.st_mode) & 0o022),
                    'ROOT generated directory ownership/mode differs')
                directory_stamp = stamp(before)
                members = inventory(directory_fd)
                for name, expected in plan['files'].items():
                    with _held_fd(os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
                                          | os.O_NONBLOCK, dir_fd=directory_fd)) as source_fd:
                        source_before = os.fstat(source_fd)
                        caller.require(stat.S_ISREG(source_before.st_mode)
                            and source_before.st_uid == 1000 and 0 <= source_before.st_size <= 1048576
                            and stamp(source_before) == members[name],
                            'ROOT bounded generated C identity differs')
                        raw = os.read(source_fd, 1048577)
                        caller.require(len(raw) == source_before.st_size
                            and stamp(os.fstat(source_fd)) == members[name]
                            and stamp(os.stat(name, dir_fd=directory_fd, follow_symlinks=False)) == members[name],
                            'ROOT generated C changed while reading')
                        observed[name] = jit_declarations(raw)
                        caller.require(observed[name] == expected, 'fresh generated field declarations differ')
                caller.require(inventory(directory_fd) == members
                    and stamp(os.fstat(directory_fd)) == directory_stamp
                    and stamp(os.stat('_ccode', dir_fd=work_fd, follow_symlinks=False)) == directory_stamp,
                    'ROOT generated directory changed')
                verify_work(work_fd)
                with _held_fd(caller.secure_open(work_path, os.O_RDONLY | os.O_DIRECTORY)) as probe:
                    verify_work(probe)
        return {'declarations': observed, 'source_contract_sha256': plan['source_contract_sha256']}

    def kernel(self, lane='work'):
        caller.require(self._revocation_parent_fd is not None, 'ROOT authority is closed')
        p = self.permit['kernel']
        caller.exact(p, ('host', 'cpus', 'membership', 'memory_max', 'cpu_max', 'tasks_max'), 'ROOT kernel declaration')
        caller.require(os.uname().nodename == p['host']
            and sorted(os.sched_getaffinity(0)) == p['cpus'], 'actual host/affinity differs')
        membership = kernel_text('/proc/' + str(os.getpid()) + '/cgroup').splitlines()
        caller.require(membership == ['0::' + p['membership']]
            and p['membership'].startswith('/')
            and os.path.normpath(p['membership']) == p['membership'], 'actual child cgroup differs')
        root = '/sys/fs/cgroup' + p['membership']
        values = {name: kernel_text(root + '/' + name)
                  for name in ('memory.max', 'memory.swap.max', 'cpu.max', 'pids.max', 'cpu.stat')}
        caller.require(values['memory.max'] == str(p['memory_max'])
            and 0 < p['memory_max'] <= 34359738368 and values['memory.swap.max'] == '0'
            and values['cpu.max'] == p['cpu_max'] == '100000 100000'
            and values['pids.max'] == str(p['tasks_max']) and 1 <= p['tasks_max'] <= 128,
            'actual whole-tree kernel limits differ')
        stats = dict(line.split() for line in values['cpu.stat'].splitlines())
        used = int(stats['usage_usec'])
        caller.require(0 <= used <= 1200000000,
                       'whole-tree CPU allowance exhausted')
        if lane == 'work':
            self._check_work_revocation()
        return {'cgroup': p['membership'], 'whole_cgroup_cpu_usec': used,
                'memory_max': p['memory_max'], 'swap_max': 0, 'affinity': p['cpus']}

    def evidence(self, role, subject):
        reference = self.permit['roles'][role]
        caller.require(subject == {'role': role, 'reference': reference,
            'packet_sha256': self.request_sha256}, 'evidence subject differs from ROOT permit')
        raw = caller.read_record(reference, retain=True)
        record = caller.parse_json(raw)
        caller.require(type(record) is dict
            and record.get('schema') == 'stone-M25-ROOT-evidence/v1'
            and record.get('role') == role and record.get('attempt_id') == self.permit['attempt_id']
            and record.get('session') == SESSION and record.get('latch_generation') == 2,
            'ROOT evidence lineage differs')
        # ROOT's substantive verification is bound by a concrete, nonempty
        # subject. A JSON qualified/pass boolean is neither read nor accepted.
        subject_pin = self.permit['contract_subjects'][role]
        caller.require(caller.sha(subject_pin) and type(record.get('verified_subject')) is dict
            and bool(record['verified_subject'])
            and caller.digest(record['verified_subject']) == subject_pin,
            'ROOT independently verified evidence subject differs')
        self.roles_checked.add(role)
        return {'role': role, 'record_sha256': reference['sha256'], 'subject_sha256': subject_pin}

    def claim(self, subject):
        caller.require(not self.claimed and self.roles_checked == set(caller.ROLES),
                       'fresh whole claim requires all ROOT evidence')
        expected = {'attempt_id': self.packet['attempt_id'], 'helper_caps': self.packet['helper_caps'],
            'hidden_caps': self.packet['hidden_caps'], 'api_caps': self.packet['api_caps'],
            'journal_limits': self.packet['journal_limits'],
            'operation_costs_sha256': caller.digest(self.packet['operation_costs'])}
        caller.require(subject == expected, 'whole claim shape/ownership differs')
        record = self.permit['claim']
        caller.exact(record, ('path', 'body', 'sha256'), 'ROOT fresh claim')
        body = record['body']
        caller.require(type(body) is dict and body.get('attempt_id') == self.packet['attempt_id']
            and body.get('whole_allowance_subject_sha256') == caller.digest(subject),
            'whole allowance binding differs')
        plan = caller.encoding(body, pretty=True)
        caller.require(plan['sha256'] == record['sha256']
            == self.packet['parent']['whole_claim_receipt_sha256'], 'whole claim receipt pin differs')
        fd = caller.secure_open(record['path'], os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        self.claimed = True
        try:
            for chunk in caller.chunks(body, True):
                caller.write_all(fd, chunk)
            os.fsync(fd)
        finally:
            os.close(fd)
        parent = caller.secure_open(str(Path(record['path']).parent), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
        caller.read_record({'path': record['path'], 'sha256': plan['sha256'], 'bytes': plan['bytes']})
        return {'fresh_claim_sha256': plan['sha256']}

    def __call__(self, capability, call):
        caller.require(self._revocation_parent_fd is not None, 'ROOT authority is closed')
        caller.require(capability is self.capability and type(call) is caller.RootCall
            and call.packet_sha256 == self.request_sha256 and call.sequence == self.sequence + 1
            and call.sequence <= self.permit['authority_calls_max'], 'ROOT capability/sequence differs')
        bound = hashlib.sha256(call.subject).hexdigest() if type(call.subject) is bytes else caller.digest(call.subject)
        caller.require(bound == call.subject_sha256, 'ROOT call subject hash differs')
        self.sequence = call.sequence
        stage = call.stage
        if stage == 'bootstrap.authenticate':
            caller.require(self.packet is None and type(call.subject) is bytes
                and hashlib.sha256(call.subject).hexdigest() == self.request_sha256,
                'ROOT bootstrap request differs')
            self.last_state = live_state()
            self.packet = caller.validate_packet(caller.parse_json(call.subject))
            caller.validate_contracts(self.packet)
            caller.require(self.packet['attempt_id'] == self.permit['attempt_id']
                and self.packet['parent']['child_pid'] == os.getpid()
                and self.packet['evidence'] == self.permit['roles'], 'ROOT request/permit binding differs')
            self.clocks = caller.Clocks.bind(self.packet['clocks'])
            observation = {'live_D1': self.last_state, 'kernel': self.kernel()}
        elif stage.startswith('evidence.'):
            caller.require(self.packet is not None and stage[9:] in caller.ROLES, 'ROOT evidence stage')
            self.clocks.check('work')
            observation = self.evidence(stage[9:], call.subject)
        elif stage == 'claim.whole':
            self.clocks.check('work')
            self.kernel()
            observation = self.claim(call.subject)
        elif stage.startswith('gate.'):
            lane = stage[5:]
            caller.require(self.claimed and lane in ('work', 'cleanup', 'custody'), 'ROOT child gate stage')
            caller.require(call.subject == {'attempt_id': self.packet['attempt_id'], 'lane': lane},
                           'ROOT gate subject differs')
            self.clocks.check(lane)
            observation = self.kernel(lane)
        elif stage == 'runtime.bind':
            caller.require(self.claimed and self.roles_checked == set(caller.ROLES), 'ROOT runtime prerequisites')
            self.clocks.check('work')
            expected = {'stationary_signature_sha256': self.permit['portable_signature_sha256'],
                'prepared_sha256': call.subject.get('prepared_sha256'),
                'full_stationary_signature_sha256': call.subject.get('full_stationary_signature_sha256'),
                'map_binding': self.permit['map_binding'], 'time_frame': self.permit['time_frame'],
                'guard_active': True}
            caller.require(call.subject == expected and caller.sha(expected['prepared_sha256'])
                and caller.sha(expected['full_stationary_signature_sha256']), 'ROOT actual state binding differs')
            self.last_state = live_state()
            observation = {'live_D1': self.last_state, 'kernel': self.kernel(),
                           'generated_field_inventory': self.verify_jit(),
                           'verified_runtime_subject_sha256': caller.digest(call.subject)}
        else:
            raise caller.Stop('ROOT child adapter has no authority for this stage')
        encoded = caller.digest({'stage': stage, 'sequence': self.sequence, 'observation': observation,
                                 'previous': self.receipt_chain})
        self.receipt_chain = encoded
        if len(self.observations) < 32 and not stage.startswith('gate.'):
            self.observations.append({'stage': stage, 'sequence': self.sequence, 'receipt_sha256': encoded})
        receipt = self.permit['claim']['sha256'] if stage == 'claim.whole' else encoded
        return caller.RootReply(stage, self.request_sha256, bound, self.sequence,
                               'ROOT/M25/' + self.permit_sha256, receipt)

    def receipt(self):
        return {'schema': 'stone-M25-ROOT-child-authority-receipt/v1',
            'attempt_id': self.permit['attempt_id'], 'calls': self.sequence,
            'receipt_chain_sha256': self.receipt_chain, 'observations': list(self.observations),
            'claimed': self.claimed, 'roles_checked': sorted(self.roles_checked),
            'native_PASS': False, 'scientific_PASS': False}
