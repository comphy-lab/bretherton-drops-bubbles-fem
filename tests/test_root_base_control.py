"""Focused fabricated control regressions; no FEM or numerical imports."""
import ast
import copy
from contextlib import contextmanager
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def stokes_jit_fixture():
    """These two tests exercise the production Linux uid/path contract."""
    temporary_root = Path(tempfile.gettempdir())
    if (sys.platform != 'linux' or os.getuid() != 1000
            or temporary_root != temporary_root.resolve()):
        raise unittest.SkipTest('requires Linux uid 1000 and a literal no-symlink temp root')


class NoNumericalImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'scipy', 'pyoomph', '_pyoomph',
                                     '_pyoomph_core', 'mpi4py', 'gmsh'}:
            raise AssertionError('forbidden numerical import: ' + fullname)


@contextmanager
def numerical_import_fence():
    guard = NoNumericalImports()
    sys.meta_path.insert(0, guard)
    try:
        yield guard
    finally:
        sys.meta_path.remove(guard)


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    with numerical_import_fence():
        spec.loader.exec_module(module)
    return module


c = load('base_caller', 'base_caller.py')
b = load('bootstrap', 'bootstrap.py')
r = load('root_authority', 'root_authority.py')
l = load('root_native_launch', 'root_native_launch.py')
a = load('_m25_software_interface', 'runners/paper_m1_interface_base.py')


class ControlRegressions(unittest.TestCase):
    def setUp(self):
        self._fence = numerical_import_fence()
        self._fence.__enter__()

    def tearDown(self):
        self._fence.__exit__(None, None, None)

    def test_import_blocker_is_scoped(self):
        before = list(sys.meta_path)
        with numerical_import_fence() as guard:
            self.assertIs(sys.meta_path[0], guard)
        self.assertEqual(sys.meta_path, before)

    def test_private_creation_and_positive_jit_inventory(self):
        stokes_jit_fixture()
        with tempfile.TemporaryDirectory(prefix='m25-control-mode-') as directory:
            work = Path(directory)
            old = os.umask(0o002)
            try:
                self.assertEqual(l.private_creation_mode(), 0o002)
                generated = work / '_ccode'
                generated.mkdir()
                raw = b'functable->nodal_dim=2;\n'
                (generated / 'known.c').write_bytes(raw)
            finally:
                os.umask(old)
            self.assertEqual(generated.stat().st_mode & 0o777, 0o700)
            authority = r.RootAuthority.__new__(r.RootAuthority)
            authority.packet = {'directories': {'work': {'path': str(work), 'identity': c.identity(work.stat())}},
                                'api_limits': {'fields': 32, 'string_bytes': 4096}}
            authority.permit = {'jit_inventory': {'directory': str(generated),
                'files': {'known.c': r.jit_declarations(raw)}, 'field_bound': 12,
                'string_bound': 27, 'parent_depth_bound': 2, 'source_contract_sha256': '1' * 64}}
            self.assertEqual(authority.verify_jit()['declarations']['known.c'], r.jit_declarations(raw))

    def test_same_case_backing_reservation_counts_independent_copies(self):
        plan = {name: dict(numeric_bytes=0, numeric_buffers=0,
                          members_sha256='1' * 64, lifetime_sha256='2' * 64)
                for name in c.BufferReservation.MEMBERS}
        plan['decoder_events_and_keyed_copies'].update(numeric_bytes=64 * 1024**2,
                                                     numeric_buffers=2 * 97034)
        plan['signature_arrays_hash_encoding'].update(numeric_bytes=1024**2, numeric_buffers=4096)
        limits = dict(numeric_live_bytes=8589934592, numeric_buffers=262144)
        reservation = c.BufferReservation(plan, limits)
        self.assertEqual(reservation.receipt()['numeric_buffers_reserved'], 2 * 97034 + 4096)

    def test_prepared_tuple_signature_has_stable_explicit_projection(self):
        source = {'activation': [(123, [True, False])],
                  'process': {'registries': {'_meshdict': {
                      'members': [('liquid', 12), ('gas', 13)]}}}}
        expected = {'activation': [[123, [True, False]]],
                    'process': {'registries': {'_meshdict': {
                        'members': [['liquid', 12], ['gas', 13]]}}}}
        self.assertEqual(c.prepared_digest(source), c.digest(expected))
        self.assertIsInstance(source['activation'][0], tuple)

    def test_returned_resources_survive_completion_journal_failure(self):
        for name in ('snapshot', 'session_enter'):
            budget = c.PhaseBudget.__new__(c.PhaseBudget)
            budget.operations = {name: {'lane': 'work', 'reserved': 1,
                'attempted': 0, 'completed': 0, 'failed': 0, 'hidden_entry_UNKNOWN': 0}}
            budget.gate = lambda *args: None
            def journal(lane, row):
                if row['kind'] == 'graph_completed':
                    raise OSError('fabricated completion fsync failure')
            budget.record = journal
            slot, resource = c.ReturnedResource(), object()
            with self.assertRaises(OSError):
                budget.invoke(name, lambda: resource, reserved=True, retain=slot)
            self.assertTrue(slot.returned)
            self.assertIs(slot.value, resource)
            self.assertEqual(budget.operations[name]['completed'], 1)

    def test_pre_forward_refusal_does_not_break_independent_cleanup(self):
        class Authority:
            capability = object()
            sequence = 0
            def __call__(self, capability, call):
                self.assertion = capability is self.capability
                if call.sequence != self.sequence + 1:
                    raise AssertionError('sequence drift')
                self.sequence = call.sequence
                return c.RootReply(call.stage, call.packet_sha256, call.subject_sha256,
                    call.sequence, 'ROOT-software-fixture', '1' * 64)
        authority = Authority()
        observer = l.StageObserver(authority, c, dict(work=20, cleanup=20, custody=20), [False])
        gateway = c.RootGateway(observer, authority.capability, b'{}')
        observer.lane = 'cleanup'
        with self.assertRaises(c.CallNotForwarded):
            gateway.call('gate.work', {})
        self.assertEqual(gateway.sequence, authority.sequence)
        gateway.call('gate.cleanup', {})
        self.assertEqual(gateway.sequence, authority.sequence)

    def test_real_graph_prereservation_keeps_work_lane_until_cleanup(self):
        class Authority:
            capability = object()
            sequence = 0
            def __call__(self, capability, call):
                if capability is not self.capability or call.sequence != self.sequence + 1:
                    raise AssertionError('authority identity or sequence drift')
                self.sequence = call.sequence
                return c.RootReply(call.stage, call.packet_sha256, call.subject_sha256,
                    call.sequence, 'ROOT-software-fixture', '1' * 64)
        authority = Authority()
        observer = l.StageObserver(authority, c, dict(work=100, cleanup=100, custody=100), [False])
        gateway = c.RootGateway(observer, authority.capability, b'{}')
        budget = c.PhaseBudget.__new__(c.PhaseBudget)
        costs = {name: dict.fromkeys(c.HIDDEN_KEYS, 0) for name in c.CHILD_OPS}
        costs['snapshot_release']['release_calls'] = 1
        budget.packet = {'attempt_id': 'software-only', 'api_caps': dict.fromkeys(c.API_KEYS, 1),
                         'operation_costs': costs}
        budget.root, budget.clocks = gateway, types.SimpleNamespace(check=lambda lane: None)
        budget.root_closeout, budget.api_reserved, budget.lane = False, False, 'work'
        budget.operations = {}
        budget.hidden_caps = {lane: dict.fromkeys(c.HIDDEN_KEYS, 10) for lane in c.LANES}
        budget.hidden_used = {lane: dict.fromkeys(c.HIDDEN_KEYS, 0) for lane in c.LANES}
        events = []
        budget.record = lambda lane, row: events.append((lane, row))
        budget.reserve_api_once()
        for name in ('input_preflight', 'import_scope', 'backend_preflight', 'session_enter', 'load'):
            budget.invoke(name, lambda: None)
        budget.reserve_operation('snapshot_release')
        self.assertEqual((budget.lane, observer.lane), ('work', 'work'))
        self.assertEqual(budget.hidden_used['cleanup']['release_calls'], 1)
        self.assertEqual(budget.hidden_used['work']['release_calls'], 0)
        for name in ('snapshot', 'pre', 'capture', 'post', 'detach'):
            budget.invoke(name, lambda: None)
        budget.switch('cleanup')
        for name in ('restore', 'snapshot_release', 'frame_release', 'session_exit', 'source_exit'):
            budget.invoke(name, lambda: None, reserved=name == 'snapshot_release')
        budget.switch('custody')
        budget.invoke('stage_candidate', lambda: None)
        budget.reserve_operation('child_receipt')
        budget.invoke('child_receipt', lambda: None, reserved=True)
        self.assertEqual(observer.lane, 'custody')
        self.assertEqual(gateway.sequence, authority.sequence)
        self.assertEqual(set(budget.operations), set(c.CHILD_OPS))
        self.assertTrue(all(row['completed'] == 1 for row in budget.operations.values()))

    def test_environment_seal_requires_explicit_utf8_exec_locale(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(l.Stop):
                l.environment_seal()
        minimal = {'LC_ALL': 'C.UTF-8'}
        with mock.patch.dict(os.environ, minimal, clear=True):
            self.assertEqual(l.environment_seal(),
                {'keys': ['LC_ALL'], 'sha256': l.digest(minimal)})
        with mock.patch.dict(os.environ, {**minimal, 'INVOCATION_ID': 'software-only'}, clear=True):
            self.assertNotEqual(l.environment_seal()['sha256'], l.digest(minimal))

    def test_snapshot_augmentation_releases_once_and_keeps_primary(self):
        source = ast.parse((ROOT / 'runners/paper_current_m1_spectrum.py').read_text())
        backend = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == 'NativeBackend')
        method = next(n for n in backend.body if isinstance(n, ast.FunctionDef) and n.name == 'snapshot')
        class Base:
            releases = 0
            def snapshot(self, problem): return {'owned': True}
            def release_snapshot(self, saved):
                self.releases += 1
                raise OSError('fabricated release failure')
        primary = MemoryError('fabricated augmentation failure')
        def fail(_): raise primary
        cls = ast.ClassDef(name='Backend', bases=[ast.Name(id='Base', ctx=ast.Load())],
                           keywords=[], body=[method], decorator_list=[])
        module = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
        namespace = {'Base': Base, 'copy': copy, 'CACHES': ()}
        exec(compile(module, '<selected-snapshot-software>', 'exec'), namespace)
        instance = namespace['Backend']()
        instance.budget = types.SimpleNamespace(debit=fail)
        with self.assertRaises(MemoryError) as caught:
            instance.snapshot(object())
        self.assertIs(caught.exception, primary)
        self.assertEqual(instance.releases, 1)
        self.assertTrue(any('UNKNOWN' in note for note in primary.__notes__))

    def test_actual_hanging_mismatch_never_enters_master_getter(self):
        parsed = ast.parse((ROOT / 'tests/test_paper_m1_interface_base.py').read_text())
        names = {'Mock', 'Node', 'Element', 'Mesh', 'Problem', 'fixture', 'run', 'publication_bytes'}
        selected = []
        for node in parsed.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names:
                selected.append(node)
            elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {'CAPS', 'LIMITS'} for t in node.targets):
                selected.append(node)
        namespace = {'a': a, 'copy': copy, 'hashlib': hashlib, 'json': json}
        exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])),
                     '<selected-interface-fixture>', 'exec'), namespace)
        fixture = namespace['fixture'](chain=True)
        del fixture[2][0].hangs[0]
        with self.assertRaises(a.Refusal):
            namespace['run'](fixture)
        self.assertEqual(fixture[4][-1], 'is_hanging')
        self.assertNotIn('get_hanging_masters', fixture[4])

    def test_unreadable_revocation_is_a_stop(self):
        authority = r.RootAuthority.__new__(r.RootAuthority)
        authority._verify_revocation_parent = lambda: None
        authority._revocation_name, authority._revocation_parent_fd = 'REVOKE', 123
        with mock.patch.object(r.os, 'stat', side_effect=PermissionError('fabricated probe denial')):
            with self.assertRaisesRegex(c.Stop, 'revocation probe failed'):
                authority._check_work_revocation()

    def test_state_origin_is_fixed_before_any_request(self):
        seen, requests = {}, []
        class Factory:
            def __init__(self, **kwargs):
                seen.update(kwargs)
                self.url = 'https://state-staging.comphy-lab.org'
            def capabilities(self):
                requests.append('request')
        raw = b'fabricated pinned client source'
        module = types.SimpleNamespace(StateClient=Factory)
        with mock.patch.object(r, 'read_small', return_value=raw), \
             mock.patch.object(r, 'STATE_CLIENT_SHA', hashlib.sha256(raw).hexdigest()), \
             mock.patch.dict(sys.modules, {'_stone_m25_trusted_state_client': module}), \
             mock.patch.dict(os.environ, {'COMPHY_STATE_URL': 'https://state-staging.comphy-lab.org'}):
            with self.assertRaisesRegex(c.Stop, 'production State origin'):
                r.live_state()
        self.assertIs(seen['use_environment'], False)
        self.assertEqual(seen['credentials'], Path('/home/vatsal/.local/state/comphy-state/credentials.json'))
        self.assertEqual(requests, [])

    def test_unexpected_generated_c_member_refuses_complete_inventory(self):
        stokes_jit_fixture()
        with tempfile.TemporaryDirectory(prefix='m25-control-software-') as directory:
            work = Path(directory)
            generated = work / '_ccode'
            generated.mkdir(mode=0o755)
            raw = b'functable->nodal_dim=2;\n'
            (generated / 'known.c').write_bytes(raw)
            (generated / 'unexpected.c').write_bytes(raw)
            authority = r.RootAuthority.__new__(r.RootAuthority)
            authority.packet = {'directories': {'work': {'path': str(work), 'identity': c.identity(work.stat())}},
                                'api_limits': {'fields': 32, 'string_bytes': 4096}}
            authority.permit = {'jit_inventory': {'directory': str(generated),
                'files': {'known.c': r.jit_declarations(raw)}, 'field_bound': 12,
                'string_bound': 27, 'parent_depth_bound': 2, 'source_contract_sha256': '1' * 64}}
            with self.assertRaisesRegex(c.Stop, 'ROOT generated C member set differs'):
                authority.verify_jit()

    def test_launcher_pins_are_exact_sibling_bytes(self):
        for name, expected in l.PINS.items():
            self.assertEqual(hashlib.sha256((ROOT / (name + '.py')).read_bytes()).hexdigest(), expected)

    def test_manual_closeout_has_no_second_reap_interface(self):
        self.assertFalse(hasattr(c, 'parent_finish'))
        with self.assertRaisesRegex(RuntimeError, 'manual closeout'):
            b.entry(b'{}', trusted_ROOT_authenticator=lambda *args: None,
                    capability=object(), parent=True)

    def test_hash_referenced_manifest_accepts_safe_dynamic_fullname(self):
        source = {'runner_root': '/r', 'api_root': '/a', 'dependency_roots': ['/e']}
        manifest = {}
        for name, expected in c.PINS.items():
            prefix = '/r' if name.startswith(('runners', 'problems')) else '/a' if name == c.A_NAME else '/e'
            manifest[name] = dict(path=prefix + '/' + name.replace('.', '/') + '.py',
                sha256=expected, bytes=1, kind='source', package=False)
        manifest['_fixture_core'] = dict(path='/e/core.so', sha256=c.CORE,
                                         bytes=1, kind='extension', package=False)
        manifest['rich._unicode_data.unicode17-0-0'] = dict(path='/e/rich/_unicode_data/unicode17-0-0.py',
            sha256='1' * 64, bytes=1, kind='source', package=False)
        c.validate_manifest(source, manifest)


if __name__ == '__main__':
    unittest.main()
