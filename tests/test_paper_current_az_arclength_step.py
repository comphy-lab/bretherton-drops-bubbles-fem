"""Small synthetic sparse contracts. Every native-package import is blocked."""
from __future__ import annotations

import copy
import importlib.abc
import json
import math
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

class NoNative(importlib.abc.MetaPathFinder):
    attempts = []
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'pyoomph', '_pyoomph', 'mpi4py', 'gmsh'}:
            self.attempts.append(fullname)
            raise AssertionError('native import forbidden: ' + fullname)


BLOCKER = NoNative()
NATIVE_ROOTS = {'pyoomph', '_pyoomph', 'mpi4py', 'gmsh'}
IMPORT_BASELINE = frozenset(sys.modules)
assert not [name for name in IMPORT_BASELINE if name.split('.')[0] in NATIVE_ROOTS]
sys.meta_path.insert(0, BLOCKER)
import numpy as np
import pytest
from scipy import sparse
from runners import paper_current_az_arclength_step as action
assert not [name for name in sys.modules if name.split('.')[0] in NATIVE_ROOTS]


SOFTWARE_COUNTS = {'tests': 0, 'tiny_lu': 0, 'max_matrix_axis': 0}


@pytest.fixture(autouse=True)
def no_native(monkeypatch, request, tmp_path_factory):
    from scipy.sparse import linalg
    original_splu = linalg.splu
    def tiny_splu(matrix, *args, **kwargs):
        assert max(matrix.shape) <= 12
        assert SOFTWARE_COUNTS['tiny_lu'] < 100
        SOFTWARE_COUNTS['tiny_lu'] += 1
        SOFTWARE_COUNTS['max_matrix_axis'] = max(SOFTWARE_COUNTS['max_matrix_axis'], *matrix.shape)
        return original_splu(matrix, *args, **kwargs)
    monkeypatch.setattr(linalg, 'splu', tiny_splu)
    assert request.session.testscollected <= 256
    SOFTWARE_COUNTS['tests'] += 1
    def deny(*args, **kwargs):
        raise AssertionError('real FEM entry forbidden')
    monkeypatch.setattr(action.q.model, 'build_problem', deny)
    monkeypatch.setattr(action.q.model, '_native_problem_types', deny)
    monkeypatch.setattr(action.q.runner, 'pyoomph_revision', deny)
    # Model schema/geometry are explicit tiny doubles; never open a case file.
    # Identity and all five raw qualification gates still run their real code.
    def validate(c):
        assert set(c) == {'case_id', 'physics', 'mesh', 'tolerances'}
        assert isinstance(c['case_id'], str) and c['case_id']
        assert math.isfinite(c['physics']['ca_in'])
        return c
    monkeypatch.setattr(action.q.model, 'validate_case', validate)
    monkeypatch.setattr(action.q.model, 'case_geometry', lambda c: SimpleNamespace(volume=1.0))
    monkeypatch.setattr(action.q.corner, 'case_geometry', lambda c: SimpleNamespace(volume=1.0))
    assert not BLOCKER.attempts
    assert not [v for v in sys.modules if v.split('.')[0] in NATIVE_ROOTS]
    yield
    assert not BLOCKER.attempts
    assert not [v for v in sys.modules if v.split('.')[0] in NATIVE_ROOTS]
    (tmp_path_factory.getbasetemp() / 'software-counters.json').write_text(json.dumps({
        **SOFTWARE_COUNTS, 'native_import_attempts': len(BLOCKER.attempts),
        'module_import_baseline_clean': True}))


def config(k=4, ds=0.1):
    return {'ds': ds, 'orientation': 1, 'max_corrections': k,
            'arclength_tolerance': 1e-10, 'parameter_difference': 1e-5,
            'max_dofs': 12, 'max_jacobian_nnz': 144, 'max_border_nnz': 169,
            'max_history_values_per_pass': 64}


def budget(**overrides):
    caps = dict.fromkeys(action.CAPS, 100000)
    caps.update(overrides)
    reserve = dict.fromkeys(action.CAPS, 0)
    reserve.update(snapshot=2, restore=2, signature_calls=2, continuation_read=2,
                   invariant=4, dof_read=2)
    return action.Budget(caps, reserve, sink=lambda event: None, boundary=lambda cleaning: None)


def case(p=0.02, label='reference'):
    return {'case_id': 'synthetic-' + label,
            'physics': {'ca_in': p, 'bond': 1.56, 'problem': 'finite_gas_bubble'},
            'mesh': {'template': action.q.TEMPLATE['class']},
            'tolerances': dict(action.q.shared.GATES)}


class Backend:
    """Independent mock with complete explicit current-process inventory."""
    def __init__(self, b, *, nonlinear=False, fault=None):
        self.budget, self.nonlinear, self.fault = b, nonlinear, fault
        self.problems, self.calls, self.snapshots = [], [], []
        self.saved, self.released, self.count = {}, 0, {}
        self.child_phase = False

    def fail(self, name):
        self.calls.append(name)
        self.count[name] = self.count.get(name, 0) + 1
        if self.fault in (name, (name, self.count[name])):
            raise KeyboardInterrupt('primary ' + name)

    def make_problem(self, d):
        p = d['case']['physics']['ca_in']
        u = list(d.get('u', [-p]))
        problem = SimpleNamespace(u=u, p=p, case=copy.deepcopy(d['case']),
            invariants={'history': [[0.3, 0.2], [0.1, -0.1]], 'pin': [True, False],
                        'activation': [True, False], 'owners': [17, 18, 19, 20],
                        # A synthetic extra invariant, not an assertion that
                        # real native cache objects can be snapshotted/restored.
                        'mode': 0, 'residual': '', 'native_cache': []},
            derivative=[], current=[], _last_arclength_parameter=None,
            _solve_in_arclength_conti=None, _bifurcation_tracking_parameter_name=None,
            get_bifurcation_tracking_mode=lambda: '')
        declared = copy.deepcopy(problem.case)
        declared['physics'].pop('ca_in')
        problem.invariants.update(histories=problem.invariants['history'], layout=[0],
            pins=problem.invariants['pin'], pinned=[], mask=[False], time=1.0,
            case_without_ca=declared)
        return problem

    def require_empty(self, p):
        self.budget.debit('continuation_read')
        if (p.derivative or p.current or p._last_arclength_parameter is not None
                or p._solve_in_arclength_conti is not None
                or p._bifurcation_tracking_parameter_name is not None):
            raise action.Refusal('nonempty or parked continuation')

    def observe(self, p):
        self.budget.debit('dof_read')
        return {'u': list(p.u), 'p': p.p, 'invariants': copy.deepcopy(p.invariants)}

    def check_invariants(self, p, before):
        self.budget.debit('invariant')
        self.require_empty(p)
        if p.invariants != before['invariants']:
            raise action.Refusal('invariant mutation')

    def signature(self, p):
        self.budget.debit('signature_calls')
        return {'u': list(p.u), 'p': p.p, 'case': copy.deepcopy(p.case),
                'invariants': copy.deepcopy(p.invariants), 'actual_pins': [True, False]}

    def snapshot(self, p):
        self.budget.debit('snapshot')
        self.fail('snapshot')
        saved = {'before': self.signature(p), 'raw': copy.deepcopy(vars(p))}
        self.snapshots.append(saved)
        return saved

    def restore(self, p, saved):
        self.budget.debit('restore')
        self.fail('restore')
        vars(p).clear(); vars(p).update(copy.deepcopy(saved['raw']))
        self.fail('after_restore')

    def release_snapshot(self, saved):
        self.released += 1
        self.fail('release')

    def process_evidence(self, saved):
        self.fail('evidence')
        return {'process_before': saved['before']['invariants'],
                'process_after': saved['before']['invariants']}

    def write_parameter(self, p, value):
        p.p = value
        p.case['physics']['ca_in'] = value
        self.fail('after_parameter')

    def parameter_hook(self, p):
        self.fail('parameter_hook')

    def write_dofs(self, p, values):
        p.u = list(values)
        self.fail('after_dof')

    def update_hook(self, p):
        self.child_phase = True
        self.fail('update_hook')
        if isinstance(self.fault, str) and self.fault.startswith('mutate_'):
            p.invariants[self.fault[7:]] = ['corrupted']
        if self.fault == 'swallowed':
            try:
                self.budget.forbid('solve')
            except action.Refusal:
                pass

    def residual(self, p):
        self.fail('after_residual')
        u = np.array(p.u)
        return u * u + p.p if self.nonlinear else u + p.p

    def jacobian(self, p):
        self.fail('after_assembly')
        return self.residual(p), sparse.diags(2 * np.array(p.u) if self.nonlinear else np.ones(len(p.u)), format='csr')

    @contextmanager
    def session(self, d, output, b):
        assert b is self.budget
        b.debit('construct'); b.debit('initialise')
        p = self.make_problem(d)
        self.problems.append(p)
        try:
            yield p
        finally:
            self.fail('teardown')

    def load_input(self, p, d):
        self.budget.debit('load_state'); self.fail('load_input')
        return [{'mesh': name, 'encoded_record_coverage': True} for name in ('gas', 'liquid')]

    def input_metadata(self, p, d):
        return {'case': copy.deepcopy(d['case']), 'layout': [0], 'actual_pins': [True],
                'positional_dof_mask': [False], 'topology': 'mock-one-dof', 'model': 'mock'}

    def measures(self, p, c):
        self.budget.debit('measure_calls'); self.budget.debit('get_residuals')
        self.fail('qualification')
        volume = action.q.model.case_geometry(c).volume
        values = {'stationary_residual_linf': 0.0, 'lower_pressure_rms': 0.0,
                  'lower_pressure_squared_integral': 0.0, 'lower_port_area': 1.0,
                  'lower_flux': 0.2, 'upper_flux': 0.2,
                  'gas_volume': volume, 'surface_volume': volume}
        if self.child_phase:
            if self.fault == 'raw_residual': values['stationary_residual_linf'] = 1e-7
            if self.fault == 'raw_pressure':
                values['lower_pressure_rms'] = 2e-6
                values['lower_pressure_squared_integral'] = 4e-12
            if self.fault == 'raw_flux': values['upper_flux'] += 2e-8
            if self.fault == 'raw_volume': values['gas_volume'] *= 1 + 2e-6
            if self.fault == 'raw_surface': values['surface_volume'] *= 1 + 2e-6
        return values

    def compliance(self, p):
        self.budget.debit('bc_calls'); self.fail('compliance')
        return {'current_declared_setup_and_reapplication': True, 'actual_pins': [True, False],
                'constraints': {'coupled_globals': ['globals/U', 'gas_volume/pressure'],
                                'strong_velocity_slots': 2, 'fixed_coordinate_slots': 2}}

    def save_case(self, c, path):
        self.budget.debit('storage_bytes', len(json.dumps(c).encode()))
        self.fail('save_case')
        self.child_case = copy.deepcopy(c)
        return {'path': str(path), 'sha256': 'c' * 64}

    def save(self, p, path):
        self.budget.debit('save_state')
        self.saved[str(path)] = copy.deepcopy(vars(p))
        self.fail('after_save')

    def state_record(self, path):
        return {'path': str(path), 'sha256': 'd' * 64}

    def child_declaration(self, d, c, record, signature):
        return {**copy.deepcopy(d), 'case': copy.deepcopy(c), 'case_record': record}

    def roundtrip_child(self, p, d, state):
        self.budget.debit('load_state')
        vars(p).clear(); vars(p).update(copy.deepcopy(self.saved[str(state)]))
        self.fail('roundtrip')
        return [{'mesh': name, 'encoded_record_coverage': True} for name in ('gas', 'liquid')]

    def load_child(self, p, d, state):
        receipts = self.roundtrip_child(p, d, state)
        self.fail('cold_load')
        if self.fault == 'cold_mismatch': p.u[0] += 1
        return receipts

    def custody(self, inputs):
        self.fail('custody')
        return {'synthetic_immutable': True}

    def lineage(self, inputs):
        return ['synthetic-previous', 'synthetic-reference']


def setup(nonlinear=False, fault=None):
    b = budget()
    backend = Backend(b, nonlinear=nonlinear, fault=fault)
    p = backend.make_problem({'case': case(0 if nonlinear else 0.02), 'u': [0 if nonlinear else -0.02]})
    reference = backend.observe(p)
    previous = copy.deepcopy(reference)
    previous['p'] = -0.01 if nonlinear else 0.01
    previous['u'] = [-0.1] if nonlinear else [-0.01]
    return b, backend, p, previous, reference


def test_sparse_border_crosses_singular_jacobian_at_zero_parameter_tangent():
    b = budget()
    du, dp = action.sparse_correction(sparse.csr_matrix((1, 1)), [1], [1], 0,
                                      [0.01], 0.0, b, config())
    assert du == pytest.approx([0.0])
    assert dp == pytest.approx(-0.01)
    assert b.used['sparse_factor'] == b.used['sparse_solve'] == 1


def test_full_corrector_f_equals_u_squared_plus_p_at_tp_zero():
    b, be, p, prev, ref = setup(nonlinear=True)
    baseline = copy.deepcopy(vars(p))
    result, evidence = action.transaction(be, p, b, lambda: action.correct(
        be, p, b, prev, ref, config(k=1), tangent_override=([1], 0)))
    assert result['u'] == pytest.approx([0.1])
    assert result['p'] == pytest.approx(-0.01, abs=1e-10)
    assert result['progress'].completed_corrections == 1
    assert result['constraint'] == pytest.approx(0)
    assert evidence['full_current_process_restored'] is True
    assert vars(p) == baseline


def test_converged_predictor_requires_zero_corrections_even_with_k_zero():
    b, be, p, prev, ref = setup()
    result, _ = action.transaction(be, p, b, lambda: action.correct(be, p, b, prev, ref, config(k=0)))
    progress = result['progress']
    assert progress.attempted_corrections == progress.completed_corrections == 0
    assert b.used['jacobian_assembly'] == b.used['sparse_solve'] == 0
    assert b.used['parameter_assignment'] == b.used['dof_assignment'] == 1
    assert progress.accepted_steps == 0


def test_k_plus_one_refused_before_jacobian_probe_solve_or_write():
    b, be, p, prev, ref = setup(nonlinear=True)
    baseline = copy.deepcopy(vars(p)); progress = action.Progress()
    with pytest.raises(action.Refusal, match='exhausted'):
        action.transaction(be, p, b, lambda: action.correct(be, p, b, prev, ref, config(k=0),
            progress=progress, tangent_override=([1], 0)))
    assert progress.attempted_corrections == 0
    assert b.used['jacobian_assembly'] == b.used['parameter_probe'] == b.used['sparse_solve'] == 0
    assert progress.parameter_writes_completed == progress.dof_writes_completed == 1
    assert vars(p) == baseline


@pytest.mark.parametrize('n', [1, 2, 11])
def test_all_global_couplings_retained_and_no_dense_square(monkeypatch, n):
    b = budget(); c = config()
    diagonal = np.arange(1, n + 1, dtype=float)
    J = sparse.diags(diagonal, format='csr')
    def no_dense(*args, **kwargs):
        raise AssertionError('dense conversion forbidden')
    monkeypatch.setattr(type(J), 'toarray', no_dense)
    du, dp = action.sparse_correction(J, np.ones(n), np.ones(n), 0, np.ones(n), 0, b, c)
    assert np.max(np.abs(J @ du + dp + 1)) < 1e-12
    assert np.sum(du) == pytest.approx(0, abs=1e-12)


@pytest.mark.parametrize('key,value', [('orientation', 0), ('orientation', True), ('ds', 0),
    ('max_corrections', -1), ('max_corrections', 1.5), ('arclength_tolerance', float('nan')),
    ('parameter_difference', 0), ('max_dofs', 0),
    ('max_history_values_per_pass', 0), ('max_history_values_per_pass', True),
    ('max_history_values_per_pass', 1.5)])
def test_invalid_limits_refused(key, value):
    c = config(); c[key] = value
    with pytest.raises(action.Refusal): action.settings(c)


def test_secant_normalisation_orientation_and_equal_ca_refusal():
    tu, tp = action.tangent([0, 0], 0, [2, 4], 3, -1)
    assert np.dot(tu, tu) / 2 + tp * tp == pytest.approx(1)
    assert tp < 0 and np.all(tu < 0)
    with pytest.raises(action.Refusal): action.tangent([0], 0, [1], 0, 1)


def test_parameter_probe_preserves_complete_iterate_even_when_hook_raises():
    b, be, p, _, _ = setup(fault='parameter_hook')
    baseline = copy.deepcopy(vars(p))
    with pytest.raises(KeyboardInterrupt, match='primary parameter_hook'):
        action.parameter_probe(be, p, b, np.array([0.0]), 1e-5)
    assert vars(p) == baseline and be.released == 1
    assert b.used['parameter_probe'] == b.used['parameter_assignment'] == 1


def test_nested_cleanup_reserves_do_not_spend_the_outer_reserve():
    b = budget(restore=4)
    with b.protect_cleanup():
        with b.protect_cleanup():
            with pytest.raises(action.Refusal): b.debit('restore')
            with b.cleanup(): b.debit('restore', 2)
        with pytest.raises(action.Refusal): b.debit('restore')
        with b.cleanup(): b.debit('restore', 2)
    assert b.used['restore'] == 4


def test_failing_ledger_sink_is_terminal_and_count_is_not_refunded():
    def fail(event): raise OSError('ledger fsync')
    b = budget(); b.sink = fail
    with pytest.raises(OSError): b.debit('predictor_entry')
    assert b.used['predictor_entry'] == 1
    with pytest.raises(action.Refusal): b.debit('predictor_entry')
    assert b.used['predictor_entry'] == 1


class TinyData:
    def __init__(self, reads, *, nv=1, nt=2, value=0.25):
        self.reads, self.nv, self.nt, self.history_value = reads, nv, nt, value
    def nvalue(self): return self.nv
    def ntstorage(self): return self.nt
    def value_at_t(self, t, i):
        self.reads.append((id(self), t, i))
        return self.history_value + t + i


def tiny_history_problem(nodes=1):
    reads = []
    shared = TinyData(reads)
    position = TinyData(reads, nv=0, nt=3)
    node = TinyData(reads, nt=3)
    node.variable_position_pt = lambda: position
    element = SimpleNamespace(ninternal_data=lambda: 1, internal_data_pt=lambda i: shared)
    bulk = SimpleNamespace(nodes=lambda: [node] * nodes, elements=lambda: [element])
    ode = SimpleNamespace(get_element=lambda: element)
    interface = SimpleNamespace(get_full_name=lambda: 'liquid/interface', elements=lambda: [element])
    return SimpleNamespace(_meshdict={'liquid': bulk, 'globals': ode},
                           _interfacemeshes=[interface]), reads


@pytest.mark.parametrize('nodes', [1, 6])
def test_history_one_aggregate_predebit_preserves_duplicate_semantic_slots(nodes):
    p, reads = tiny_history_problem(nodes)
    b = budget(); be = action.NativeBackend(); be.budget = b
    be.max_history_values_per_pass = 64
    def sink(event):
        if event['operation'] == 'storage_values': assert reads == []
    b.sink = sink
    record = be.history_record(p)
    debits = [e for e in b.events if e['operation'] == 'storage_values']
    assert len(debits) == 1 and debits[0]['units'] == 2 * nodes + 3
    assert len(reads) == 2 * nodes + 3
    assert len(record) == 2 * nodes + 3
    assert record[0][0] == ['globals', 'ode', 0]
    assert record[-2][0] == ['liquid', 'element', 0, 0]
    assert record[-1][0] == ['liquid/interface', 'interface', 0, 0]
    assert record[0][3] == record[-2][3] == record[-1][3]
    assert record[1][3] == [[1.25], [2.25]]
    assert record[2][1:] == [0, 3, [[], []]]


@pytest.mark.parametrize('refusal', ['ceiling', 'allowance', 'unbound'])
def test_history_refuses_before_any_value_read(refusal):
    p, reads = tiny_history_problem(2)
    b = budget(storage_values=0 if refusal == 'allowance' else 100)
    be = action.NativeBackend(); be.budget = b
    if refusal != 'unbound': be.max_history_values_per_pass = 1 if refusal == 'ceiling' else 64
    with pytest.raises(action.Refusal): be.history_record(p)
    assert reads == [] and b.used['storage_values'] == 0


def test_child_identity_is_deterministic_binds_provenance_and_only_changes_ca_identity():
    previous, reference = case(0.01, 'previous'), case()
    provenance = {k: {'path': '/synthetic/' + k, 'sha256': v * 64}
                  for k, v in (('previous', 'a'), ('reference', 'b'))}
    make = lambda **kw: action.child_case_for(previous, reference, kw.get('ca', 0.03),
                                             kw.get('action', 'tiny-step'), kw.get('parents', provenance))
    child = make()
    assert child == make()
    assert child['case_id'] not in {previous['case_id'], reference['case_id']}
    action.az.ca.validate_child_case(reference, child)
    changed = copy.deepcopy(provenance); changed['reference']['sha256'] = 'c' * 64
    assert len({child['case_id'], make(ca=0.04)['case_id'], make(action='other')['case_id'],
                make(parents=changed)['case_id']}) == 4


def test_runtime_input_compatibility_refuses_equal_identity_at_distinct_ca():
    meta = {'case': case(), 'layout': [0], 'actual_pins': [True],
            'positional_dof_mask': [False], 'topology': 'tiny', 'model': 'tiny'}
    previous = copy.deepcopy(meta); previous['case']['physics']['ca_in'] = 0.01
    with pytest.raises(action.Refusal, match='distinct input case identities'):
        action.compatible_inputs(previous, meta)


def test_compact_arclength_has_float64_digests_and_fixed_publication_shape():
    import hashlib
    import struct
    b, be, p, prev, ref = setup()
    solved, _ = action.transaction(be, p, b, lambda: action.correct(be, p, b, prev, ref, config(k=0)))
    original = copy.deepcopy(solved['reference'])
    small = action.compact_arclength(solved, b)
    assert small['u']['sha256'] == hashlib.sha256(struct.pack('<d', solved['u'][0])).hexdigest()
    assert small['u']['shape'] == [1] and small['u']['dtype'] == '<f8'
    assert small['reference']['format'] == 'sha256-reference-semantic-tree-f64le-v1'
    assert solved['reference'] == original
    solved['reference']['invariants']['histories'] = [[float(i)] for i in range(48)]
    large = action.compact_arclength(solved, b)
    assert len(json.dumps(large)) - len(json.dumps(small)) < 32
    assert 'histories' not in json.dumps(large) and 'history' not in json.dumps(large)
    assert large['reference']['sha256'] != small['reference']['sha256']
    assert large['reference']['shape']['float64_values'] > small['reference']['shape']['float64_values']
    reordered = dict(reversed(list(solved['reference'].items())))
    solved['reference'] = reordered
    assert action.compact_arclength(solved, b) == large
    assert b.used['digest_buffer_bytes'] == 3 * (2048 + 8 + 8)


def semantic_solved():
    invariants = {'histories': [], 'layout': {}, 'pins': [], 'pinned': {},
                  'mask': [], 'time': 1.0, 'case_without_ca': {},
                  'handler_identity': 101, 'process': {'registry': 202}}
    return {'u': [1.0], 'p': 0.02, 'constraint': 0.0, 'residual_linf': 0.0,
            'tangent': {'u': [1.0], 'p': 0.0}, 'suggested_ds': 0.1,
            'automatic_retry': False, 'reference': {'u': [1.0], 'p': 0.02,
                                                  'invariants': invariants}}


def test_semantic_reference_ignores_only_inventory_and_keeps_full_observation():
    solved = semantic_solved(); b = budget()
    before = copy.deepcopy(solved)
    first = action.compact_arclength(solved, b)
    assert solved == before
    solved['reference']['invariants']['handler_identity'] = 303
    solved['reference']['invariants']['process'] = {
        'registries': {'identity': 404, 'members': [505]}, 'steppers': [{'identity': 606}],
        'recovery_identity': 707, 'activation': [(808, [True])],
        'solver_compiler_assembler': [909]}
    assert action.compact_arclength(solved, b) == first
    solved['reference']['invariants'] = dict(reversed(list(solved['reference']['invariants'].items())))
    assert action.compact_arclength(solved, b) == first


@pytest.mark.parametrize('key', ['u', 'p', 'histories', 'layout', 'pins', 'pinned', 'mask',
                                 'time', 'case_without_ca'])
def test_semantic_reference_is_sensitive_to_each_selected_field(key):
    solved = semantic_solved()
    before = action.compact_arclength(solved, budget())['reference']['sha256']
    target = solved['reference'] if key in {'u', 'p'} else solved['reference']['invariants']
    target[key] = 'changed-semantic-value'
    if key in {'u', 'p'}:
        target[key] = [2.0] if key == 'u' else 0.03
    assert action.compact_arclength(solved, budget())['reference']['sha256'] != before


def test_semantic_reference_fixed_one_dof_encoding_and_debits():
    import hashlib
    import struct
    # Explicit sorted typed-tree bytes for this fixture, including all seven
    # invariant keys. No production encoder is used to construct the oracle.
    def string(value): return b's' + struct.pack('<Q', len(value)) + value
    empty_dict = b'd' + struct.pack('<Q', 0)
    empty_list = b'l' + struct.pack('<Q', 0)
    expected = b'd' + struct.pack('<Q', 3) + string(b'invariants') + b'd' + struct.pack('<Q', 7)
    expected += string(b'case_without_ca') + empty_dict
    expected += string(b'histories') + empty_list + string(b'layout') + empty_dict
    expected += string(b'mask') + empty_list + string(b'pinned') + empty_dict
    expected += string(b'pins') + empty_list + string(b'time') + b'f' + struct.pack('<d', 1.0)
    expected += string(b'p') + b'f' + struct.pack('<d', 0.02)
    expected += string(b'u') + b'l' + struct.pack('<Q', 1) + b'f' + struct.pack('<d', 1.0)
    b = budget(); result = action.compact_arclength(semantic_solved(), b)
    assert result['reference']['sha256'] == hashlib.sha256(expected).hexdigest()
    assert result['reference']['shape']['items'] == 22
    assert b.used['digest_items'] == 46
    assert b.used['digest_buffer_bytes'] == 2064
    assert b.used['digest_bytes'] >= len(expected) + 16
