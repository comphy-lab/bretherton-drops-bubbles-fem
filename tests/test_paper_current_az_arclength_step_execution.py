"""Synthetic lifecycle discrimination; no native simulation or payload reads."""
from __future__ import annotations

import copy
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

IMPORT_BASELINE = frozenset(sys.modules)
assert not [name for name in IMPORT_BASELINE
            if name.split('.')[0] in {'pyoomph', '_pyoomph', 'mpi4py', 'gmsh'}]
from test_paper_current_az_arclength_step import action, budget, config, case, setup, Backend, tiny_history_problem
from test_paper_current_az_arclength_step import no_native  # autouse fixture in both modules
import numpy as np
import pytest


def inputs():
    return {'previous': {'case': case(0.01, 'previous'), 'u': [-0.01]},
            'reference': {'case': case(0.02), 'u': [-0.02]}}


def lifecycle(be, b, parents, cfg, output):
    return action.lifecycle(be, b, parents, cfg, output, action_id='tiny-step',
        provenance={role: {'path': '/synthetic/' + role, 'sha256': digit * 64}
                    for role, digit in (('previous', 'a'), ('reference', 'b'))})


def test_complete_lifecycle_solved_case_lineage_and_exact_parent_restore(tmp_path):
    b = budget(); be = Backend(b)
    parents = inputs(); original = copy.deepcopy(parents)
    result = lifecycle(be, b, parents, config(k=0), tmp_path)
    assert result['progress']['accepted_steps'] == 0
    assert result['progress']['update_status'] == 'QUALIFIED_PENDING_PROCESS_EXIT'
    assert result['progress']['completed_corrections'] == 0
    assert result['native_qualified'] is False
    assert result['kind'] != action.az.KIND
    assert result['schema'] == action.SCHEMA + '/candidate'
    solved_ca = result['arclength']['p']
    assert solved_ca != parents['reference']['case']['physics']['ca_in']
    assert result['solved_case']['physics']['ca_in'] == solved_ca
    assert result['solved_case']['case_id'] not in {v['case']['case_id'] for v in parents.values()}
    assert be.child_case['physics']['ca_in'] == solved_ca
    assert result['case']['path'].endswith('solved-case.json')
    assert result['checks']['warm'] == result['checks']['cold']
    assert parents == original
    assert len(be.problems) == 3
    assert be.problems[1].case == parents['reference']['case']
    assert be.problems[1].u == parents['reference']['u']
    assert be.problems[2].case['physics']['ca_in'] == solved_ca
    assert be.problems[2].case == result['solved_case'] == be.child_case
    assert not any(result['nonclaims'].values())
    assert result['cache_contract'] == action.CACHE_CONTRACT
    assert result['cache_contract']['native_internal_matrix_factor_cache_identity'] == 'UNESTABLISHED'
    assert result['restoration']['reference']['cache_contract'] == action.CACHE_CONTRACT
    assert be.released == 4


@pytest.mark.parametrize('fault,completed_parameter,completed_dof,postchecks', [
    ('after_parameter', 0, 0, 0), ('parameter_hook', 1, 0, 0),
    ('after_dof', 1, 0, 0), ('update_hook', 1, 1, 0)])
def test_partial_updates_restored_and_completion_counters_truthful(fault, completed_parameter,
                                                                  completed_dof, postchecks):
    b, be, p, prev, ref = setup(fault=fault)
    baseline = copy.deepcopy(vars(p)); progress = action.Progress()
    with pytest.raises(KeyboardInterrupt, match='primary ' + fault):
        action.transaction(be, p, b, lambda: action.correct(be, p, b, prev, ref,
                                                          config(), progress=progress))
    assert vars(p) == baseline
    assert progress.parameter_writes_completed == completed_parameter
    assert progress.dof_writes_completed == completed_dof
    assert progress.completed_postchecks == postchecks
    assert progress.accepted_steps == 0
    assert progress.update_status == 'PARTIAL_OR_INTERRUPTED'
    assert b.used['update_attempt'] == 1


@pytest.mark.parametrize('fault', ['after_assembly', ('after_residual', 2), ('parameter_hook', 2)])
def test_corrector_and_probe_failure_restore_parent(fault):
    b, be, p, prev, ref = setup(nonlinear=True, fault=fault)
    baseline = copy.deepcopy(vars(p)); progress = action.Progress()
    with pytest.raises(KeyboardInterrupt):
        action.transaction(be, p, b, lambda: action.correct(be, p, b, prev, ref, config(),
            progress=progress, tangent_override=([1], 0)))
    assert vars(p) == baseline
    assert progress.accepted_steps == 0
    assert progress.attempted_corrections == 1


@pytest.mark.parametrize('name', ['history', 'pin', 'activation', 'owners', 'mode', 'residual', 'native_cache'])
def test_invariant_mutation_is_rejected_and_parent_restored(name):
    b, be, p, prev, ref = setup(fault='mutate_' + name)
    baseline = copy.deepcopy(vars(p))
    with pytest.raises(action.Refusal, match='invariant mutation'):
        action.transaction(be, p, b, lambda: action.correct(be, p, b, prev, ref, config()))
    assert vars(p) == baseline


@pytest.mark.parametrize('fault', ['after_save', 'save_case', ('qualification', 3), 'roundtrip',
    'cold_load', 'cold_mismatch', ('teardown', 2), ('compliance', 3), ('custody', 2)])
def test_qualification_storage_cold_or_teardown_failure_never_accepts(tmp_path, fault):
    b = budget(); be = Backend(b, fault=fault)
    with pytest.raises((KeyboardInterrupt, action.Refusal)):
        lifecycle(be, b, inputs(), config(), tmp_path)
    assert be.progress.accepted_steps == 0
    if len(be.problems) >= 2:
        assert be.problems[1].u == [-0.02]
        assert be.problems[1].p == 0.02
        assert be.problems[1].case == inputs()['reference']['case']


@pytest.mark.parametrize('fault', ['raw_residual', 'raw_pressure', 'raw_flux', 'raw_volume', 'raw_surface'])
def test_each_raw_gate_rejects_an_algebraically_converged_predictor(tmp_path, fault):
    b = budget(); be = Backend(b, fault=fault)
    with pytest.raises(ValueError, match='failed numerical qualification'):
        lifecycle(be, b, inputs(), config(k=0), tmp_path)
    assert b.used['sparse_factor'] == 0
    assert be.progress.completed_corrections == 0
    assert be.progress.accepted_steps == 0
    assert be.problems[1].p == 0.02 and be.problems[1].u == [-0.02]


def test_primary_interrupt_preserved_if_cleanup_also_fails():
    b, be, p, _, _ = setup(fault='restore')
    def primary(): raise KeyboardInterrupt('original-primary')
    with pytest.raises(KeyboardInterrupt, match='original-primary') as caught:
        action.transaction(be, p, b, primary)
    assert any('restoration unverified' in note for note in caught.value.__notes__)
    assert be.released == 1


@pytest.mark.parametrize('fault', ['restore', 'after_restore', 'release', 'evidence'])
def test_restore_or_evidence_failure_never_returns_an_accepted_child(fault):
    b, be, p, _, _ = setup(fault=fault)
    with pytest.raises(KeyboardInterrupt):
        action.transaction(be, p, b, lambda: {'algebraically_solved': True})
    assert b.used['restore'] == 1


@pytest.mark.parametrize('field', ['derivative', 'current', '_last_arclength_parameter',
                                    '_solve_in_arclength_conti', '_bifurcation_tracking_parameter_name'])
def test_unsupported_continuation_refused_before_any_snapshot_or_mutation(field):
    b, be, p, prev, ref = setup()
    setattr(p, field, [9] if field in ('derivative', 'current') else 'Ca_in')
    before = copy.deepcopy(vars(p))
    with pytest.raises(action.Refusal, match='continuation'):
        action.transaction(be, p, b, lambda: action.correct(be, p, b, prev, ref, config()))
    assert vars(p) == before
    assert b.used['snapshot'] == b.used['parameter_assignment'] == b.used['dof_assignment'] == 0


def test_native_sentinel_reads_empty_buffers_without_initialising_or_resetting():
    b = budget(); calls = []
    p = SimpleNamespace(get_arclength_dof_derivative_vector=lambda: calls.append('derivative') or [],
                        get_arclength_dof_current_vector=lambda: calls.append('current') or [],
                        get_bifurcation_tracking_mode=lambda: '')
    action.empty_continuation(p, b)
    assert calls == ['derivative', 'current']
    p.get_arclength_dof_current_vector = lambda: [1]
    with pytest.raises(action.Refusal, match='nonempty'):
        action.empty_continuation(p, b)
    assert b.used['snapshot'] == 0


@pytest.mark.parametrize('route', action.FORBIDDEN)
def test_forbidden_routes_remain_terminal_if_swallowed(route):
    b = budget(); be = Backend(b)
    cls = type('Problem', (), {route: lambda self: 'unsafe'})
    with pytest.raises(action.Refusal, match='swallowed'):
        with action.guarded(cls, be):
            try: getattr(cls(), route)()
            except action.Refusal: pass
    assert b.denied == [route]
    with pytest.raises(action.Refusal): b.boundary()


def test_swallowed_forbidden_call_during_hook_restores_then_fails():
    b, be, p, prev, ref = setup(fault='swallowed')
    before = copy.deepcopy(vars(p))
    with pytest.raises(action.Refusal, match='terminal'):
        action.transaction(be, p, b, lambda: action.correct(be, p, b, prev, ref, config()))
    assert vars(p) == before
    assert b.used['restore'] == 1


def test_native_metadata_preflight_checks_fences_without_native_entry(monkeypatch):
    calls = []
    fence = {'synthetic_fence': True}
    monkeypatch.setattr(action.q, 'runtime_fences', lambda resources: calls.append(resources) or fence)
    backend = action.NativeBackend()
    assert backend.preflight({'synthetic_resources': True}) == fence
    assert calls == [{'synthetic_resources': True}]
    assert backend.preflight_fence == fence
    assert not hasattr(backend, 'problem')


@pytest.mark.parametrize('fault', ['source_pin', 'resource_fence', 'missing_route'])
def test_native_preflight_refuses_real_missing_prerequisites(monkeypatch, fault):
    monkeypatch.setattr(action.q, 'runtime_fences', lambda resources: {})
    if fault == 'source_pin':
        monkeypatch.setattr(action.q.model, 'PYOOMPH_COMMIT', '0' * 40)
    elif fault == 'missing_route':
        monkeypatch.setattr(action.az.NativeBackend, 'restore', None)
    else:
        def fail(resources): raise action.Refusal('runtime resource fence unavailable')
        monkeypatch.setattr(action.q, 'runtime_fences', fail)
    with pytest.raises(action.Refusal): action.NativeBackend().preflight({})


def test_old_pre_snapshot_canonicalisation_defect_is_detected():
    # A wrong implementation which empties the sentinel before snapshot would
    # enter the body, then restore a canonicalised parent, losing these bytes.
    b, be, p, _, _ = setup(); p.current = [71.0]
    before = copy.deepcopy(vars(p)); entered = []
    with pytest.raises(action.Refusal):
        action.transaction(be, p, b, lambda: entered.append(True))
    assert entered == [] and p.current == [71.0] and vars(p) == before
    assert not be.snapshots


@pytest.mark.parametrize('mutation', ['dof', 'parameter'])
def test_probe_refuses_hook_changes_to_fixed_iterate(mutation):
    b, be, p, _, _ = setup(); baseline = copy.deepcopy(vars(p))
    def mutate(problem):
        if mutation == 'dof': problem.u[0] += 1
        else: problem.p += 1
    be.parameter_hook = mutate
    with pytest.raises(action.Refusal, match='probe hook'):
        action.parameter_probe(be, p, b, np.array([0.0]), 1e-5)
    assert vars(p) == baseline


def test_probe_residual_failure_restores_every_history_and_owner():
    b, be, p, _, _ = setup(fault='after_residual')
    baseline = copy.deepcopy(vars(p))
    with pytest.raises(KeyboardInterrupt, match='primary after_residual'):
        action.parameter_probe(be, p, b, np.array([0.0]), 1e-5)
    assert vars(p) == baseline
    assert b.used['restore'] == 1


def test_failed_ledger_does_not_consume_protected_rollback_or_lose_primary():
    b, be, p, prev, ref = setup(); baseline = copy.deepcopy(vars(p))
    def sink(event):
        if event['operation'] == 'residual_assembly' or event['cleanup']:
            raise OSError('primary-ledger-failure')
    b.sink = sink
    with pytest.raises(OSError, match='primary-ledger-failure'):
        action.transaction(be, p, b, lambda: action.correct(be, p, b, prev, ref, config()))
    assert vars(p) == baseline
    assert b.used['restore'] == 1 and b.cleanup_ledger_failures


def test_primary_preserved_if_session_teardown_also_raises():
    b = budget(); be = Backend(b, fault='teardown')
    with pytest.raises(KeyboardInterrupt, match='operation-primary') as caught:
        with action.safe_session(be, {'case': case()}, '.', b):
            raise KeyboardInterrupt('operation-primary')
    assert any('session teardown failed' in note for note in caught.value.__notes__)


@pytest.mark.parametrize('gate', list(action.q.shared.GATES))
def test_lifecycle_refuses_any_changed_raw_gate_before_construction(tmp_path, gate):
    b = budget(); be = Backend(b); values = inputs()
    values['reference']['case']['tolerances'][gate] *= 2
    with pytest.raises(action.Refusal, match='five raw gates'):
        lifecycle(be, b, values, config(), tmp_path)
    assert not be.problems
    assert b.used['construct'] == 0


def test_native_execute_refusal_precedes_claim_payload_or_resource_mutation(monkeypatch):
    d = {'policy_record': {'path': '/synthetic/policy.json', 'sha256': 'a' * 64}}
    record = {'path': '/synthetic/admission.json', 'sha256': 'b' * 64}
    monkeypatch.setattr(action, 'prepare', lambda value: d)
    monkeypatch.setattr(action, 'check_command', lambda *args: None)
    monkeypatch.setattr(action, 'admission_for', lambda *args: ({}, {'resources': {}}))
    def refuse(resources): raise action.Refusal('runtime resource fence unavailable')
    monkeypatch.setattr(action.q, 'runtime_fences', refuse)
    def forbidden(*args, **kwargs): raise AssertionError('must refuse before any claim')
    monkeypatch.setattr(action.q, 'require_atomic_publication', forbidden)
    with pytest.raises(action.Refusal, match='resource fence'):
        action.execute(d, record, command=[])


def test_source_contract_rejects_existing_helper_modification(monkeypatch):
    head = 'a' * 40
    component = {'head': head, 'commit': head, 'clean': True}
    environment = {'native_core': {'sha256': 'b' * 64}}
    monkeypatch.setattr(action.q.runner, 'require_pinned_environment', lambda _: None)
    monkeypatch.setattr(action.q.runner, 'component_revision', lambda _: component)
    def git(root, *args):
        if args[0] == 'diff':
            return ('\n'.join('A\t' + v for v in sorted(action.PATHS)) +
                    '\nM\trunners/paper_stationary_reconstruction.py\n').encode()
        return b''
    monkeypatch.setattr(action.q.runner, '_git', git)
    with pytest.raises(action.Refusal, match='exactly its three'):
        action.source_contract({}, component, environment)


def test_source_contract_accepts_only_exact_additions_and_bound_driver(monkeypatch):
    head = 'a' * 40
    component = {'head': head, 'commit': head, 'clean': True}
    environment = {'native_core': {'sha256': 'b' * 64}}
    monkeypatch.setattr(action.q.runner, 'require_pinned_environment', lambda _: None)
    monkeypatch.setattr(action.q.runner, 'component_revision', lambda _: component)
    def git(root, *args):
        if args[0] == 'diff': return '\n'.join('A\t' + v for v in sorted(action.PATHS)).encode()
        if args[0] == 'show': return (action.ROOT / args[1].split(':', 1)[1]).read_bytes()
        return b''
    monkeypatch.setattr(action.q.runner, '_git', git)
    policy = {'source_commit': head, 'driver_sha256': action.q.runner.sha256_file(action.ROOT / action.DRIVER),
              'pyoomph_commit': action.PIN, 'native_core_sha256': 'b' * 64}
    action.source_contract(policy, component, environment)
    policy['driver_sha256'] = 'c' * 64
    with pytest.raises(action.Refusal, match='binding differs'):
        action.source_contract(policy, component, environment)


def admission_fixture(monkeypatch):
    d = {'policy_record': {'path': '/synthetic/policy.json', 'sha256': 'a' * 64},
         'policy': {'arclength': config(k=1), 'not_after_utc': '2098-12-31T23:59:59Z'}}
    admission = {'schema': action.SCHEMA + '/admission', 'policy': d['policy_record'],
                 'reservation': {'path': '/synthetic/reservation.json', 'sha256': 'b' * 64},
                 'not_after_utc': d['policy']['not_after_utc']}
    caps = dict.fromkeys(action.CAPS, 100000)
    caps.update(predictor_entry=1, corrector_entry=1, correction_attempt=1)
    reserve = dict.fromkeys(action.CAPS, 0)
    reserve.update(action.cleanup_minima(d['policy']['arclength']))
    reservation = {'schema': action.SCHEMA + '/reservation', 'policy': d['policy_record'],
        'caps': caps, 'cleanup_reserve': reserve,
        'decoder_limits': {'max_encoded_bytes': 100, 'max_decoded_bytes': 100, 'max_header_bytes': 10},
        'resources': {'reservation_id': 'synthetic-serial', 'host': 'mock', 'cpus': [0], 'memory_bytes': 1024},
        'whole_allowance_reserved': True, 'prior_expenditure': {}, 'historical_totals': {},
        'not_after_utc': d['policy']['not_after_utc'], 'failure_storage_bytes': 100000}
    monkeypatch.setattr(action.q, 'read_bound', lambda value: reservation if 'reservation' in value['path'] else admission)
    return d, admission, reservation


def test_exact_finite_admission_vector_and_k_boundary(monkeypatch):
    d, admitted, reserved = admission_fixture(monkeypatch)
    a, r = action.admission_for({'path': '/synthetic/admission.json'}, d)
    assert a == admitted and r == reserved
    reserved['caps']['correction_attempt'] = 2
    with pytest.raises(action.Refusal, match='exact K'):
        action.admission_for({'path': '/synthetic/admission.json'}, d)


@pytest.mark.parametrize('bad', ['rollback', 'fractional_cap', 'unbound', 'cpus', 'decoder'])
def test_admission_refuses_underfunded_or_ambiguous_controls(monkeypatch, bad):
    d, _, reserved = admission_fixture(monkeypatch)
    if bad == 'rollback': reserved['cleanup_reserve']['restore'] = 0
    if bad == 'fractional_cap': reserved['caps']['hook'] = 1.2
    if bad == 'unbound': reserved['whole_allowance_reserved'] = False
    if bad == 'cpus': reserved['resources']['cpus'] = [0, 0]
    if bad == 'decoder': reserved['decoder_limits']['max_header_bytes'] = 200
    with pytest.raises(action.Refusal): action.admission_for({'path': '/synthetic/admission.json'}, d)


@pytest.mark.parametrize('operation', ['dof_read', 'invariant', 'signature_calls', 'snapshot',
                                     'coverage_calls', 'storage_values', 'continuation_read',
                                     'load_reset', 'load_stationary_hook'])
def test_admission_refuses_each_new_cleanup_floor_before_any_native_read(monkeypatch, operation):
    d, _, reserved = admission_fixture(monkeypatch)
    minimum = action.cleanup_minima(d['policy']['arclength'])
    reserved['cleanup_reserve'][operation] = minimum[operation] - 1
    with pytest.raises(action.Refusal, match='protected cleanup'):
        action.admission_for({'path': '/synthetic/admission.json'}, d)


@pytest.mark.parametrize('scenario', ['normal', 'nested', 'primary_cleanup'])
def test_actual_native_restore_observe_and_outer_signature_fit_minimal_reserve(monkeypatch, scenario):
    # Real NativeBackend.restore -> AZ restore -> require_empty -> observe ->
    # invariant_record -> signature/history_record, plus AZ's outer signature.
    # Only the old native serializer/signature/process primitives are tiny doubles.
    be = action.NativeBackend(); be.budget = budget()
    be.coverage = SimpleNamespace(receipts=[], require_bulk_receipts=lambda problem, start: None)
    cfg = config(); cfg['max_history_values_per_pass'] = 5
    be.max_history_values_per_pass = 5
    tiny, reads = tiny_history_problem()
    p = TinyLoadProblem(); vars(p).update(vars(tiny))
    be.problem, be.mode = p, 'observe'
    p.case, p.u = case(), [-0.02]
    parameters = {'Ca_in': SimpleNamespace(value=0.02), 'Bo': SimpleNamespace(value=1.56)}
    p.get_global_parameter_names = lambda: list(parameters)
    p.get_global_parameter = lambda name: parameters[name]
    p.get_current_dofs = lambda: (list(p.u), [False])
    p._azimuthal_mode_param_m = SimpleNamespace(value=0)
    p._get_solved_residual = lambda: ''
    p._set_solved_residual = lambda *args: None
    p._dirichlet_activation_snapshot = lambda: []
    p._restore_dirichlet_activation = lambda value: None
    p.get_arclength_dof_derivative_vector = lambda: []
    p.get_arclength_dof_current_vector = lambda: []
    p.get_bifurcation_tracking_mode = lambda: ''
    p.ntime_stepper = lambda: 0
    handler, recovery = object(), object()
    p.assembly_handler_pt = lambda: handler
    p.adaptive_resolve_recovery = recovery
    p._lasolver, p._eigensolver = object(), object()
    compiler, assembler = object(), object()
    p.get_ccompiler, p.get_custom_assembler = lambda: compiler, lambda: assembler
    for name in action.az.CACHES: setattr(p, name, None)
    def snapshot_bytes():
        be.budget.debit('snapshot')
        return b'tiny'
    p._snapshot_state = snapshot_bytes
    def signature(problem, azimuthal):
        problem._snapshot_state()
        return {'layout': [0], 'time': 1.0,
                'arrays': {'pinned_values_with_positions': [], 'positional_dof_mask': [False]},
                'u': list(problem.u), 'p': parameters['Ca_in'].value}
    monkeypatch.setattr(action.q.model, '_stationary_state_signature', signature)
    monkeypatch.setattr(action.q, 'actual_pins', lambda problem: [False])
    monkeypatch.setattr(action.q.NativeBackend, 'process_record', lambda self, problem: {'tiny': True})
    def loaded_fields():
        # Exact old AZ minima stand in for its native codec/BC/mesh work.
        for operation, units in action.az.CLEANUP_MINIMA.items():
            if operation not in {'restore', 'signature_calls', 'snapshot', 'load_state'}:
                debit = 6 if operation == 'coverage_calls' else units
                if operation == 'bc_calls': debit -= 2  # Counted stationary hook reapplications.
                be.budget.debit(operation, debit)
        p.u = [-0.02]; parameters['Ca_in'].value = 0.02
    p.on_loaded = loaded_fields
    saved = {'case': copy.deepcopy(p.case), 'settings': {}, 'recovery': recovery,
        'mode': 0, 'activation': [], 'solved_residual': '', 'native': b'tiny', 'exchange': {},
        'flags': {}, 'steady': [], 'caches': dict.fromkeys(action.az.CACHES),
        'anchors': SimpleNamespace(verify=lambda problem: None),
        'choices': (p._lasolver, p._eigensolver, compiler, assembler), 'configuration': {},
        'before': be.signature(p), 'process_before': be.process_record(p),
        'owned_before': be.observe(p)}
    minimum = dict.fromkeys(action.CAPS, 0); minimum.update(action.cleanup_minima(cfg))
    caps = {key: value * (2 if scenario == 'nested' else 1) for key, value in minimum.items()}
    b = action.Budget(caps, minimum, sink=lambda event: None, boundary=lambda cleaning: None)
    be.budget = b
    be.snapshot = lambda problem: saved
    released = []
    be.release_snapshot = lambda snapshot: released.append(True)
    def change():
        p.u = [0.7]; parameters['Ca_in'].value = 0.7
        p.case = case(0.7, 'changed')
        if scenario == 'primary_cleanup':
            p.fault = 'reset_interrupt'
            raise ValueError('operation-primary')
        return 'tiny-operation'
    if scenario == 'primary_cleanup':
        original_attributes = dict(vars(TinyLoadProblem))
        with pytest.raises(ValueError, match='operation-primary') as caught:
            with combined_load_guards(be):
                action.az.restored_call(be, p, b, change)
        assert any('restoration unverified' in note for note in caught.value.__notes__)
        assert released == [True] and not b.frames and be.mode == 'observe'
        assert dict(vars(TinyLoadProblem)) == original_attributes
        return
    with combined_load_guards(be):
        if scenario == 'nested':
            with b.protect_cleanup():
                result, evidence = action.az.restored_call(be, p, b, change)
                with b.cleanup():
                    be.restore(p, saved)
                    be.signature(p)
        else:
            result, evidence = action.az.restored_call(be, p, b, change)
    assert result == 'tiny-operation' and evidence['full_current_process_restored'] is True
    assert p.case == case() and p.u == [-0.02]
    factor = 2 if scenario == 'nested' else 1
    assert b.used['dof_read'] == factor and b.used['invariant'] == 3 * factor
    assert b.used['signature_calls'] == b.used['snapshot'] == 3 * factor
    assert b.used['coverage_calls'] == 10 * factor
    assert b.used['storage_values'] == minimum['storage_values'] * factor == 6 * factor
    assert b.used['continuation_read'] == 4 * factor
    assert b.used['load_reset'] == b.used['load_stationary_hook'] == factor
    assert all(event['cleanup'] for event in b.events)
    assert not b.frames


def test_complete_corrector_f_u_squared_plus_p_assembles_singular_j_at_tp_zero():
    b, be, p, _, _ = setup(nonlinear=True)
    p.u, p.p = [-0.1], -0.01
    p.case['physics']['ca_in'] = p.p
    ref = be.observe(p); prev = copy.deepcopy(ref)
    prev.update(u=[-0.2], p=-0.04)
    baseline = copy.deepcopy(vars(p)); assembled = []
    ordinary = be.jacobian
    def observe_j(problem):
        residual, J = ordinary(problem)
        assembled.append(float(J[0, 0]))
        return residual, J
    be.jacobian = observe_j
    result, _ = action.transaction(be, p, b, lambda: action.correct(be, p, b, prev, ref,
        config(k=1), tangent_override=([1], 0)))
    assert assembled == [0.0]
    assert result['u'] == pytest.approx([0.0])
    assert result['p'] == pytest.approx(0.0, abs=1e-12)
    assert result['progress'].completed_corrections == 1
    assert vars(p) == baseline


@pytest.mark.parametrize('stage', ['factor', 'solve'])
def test_sparse_failure_restores_parent_and_keeps_attempt_counts(monkeypatch, stage):
    from scipy.sparse import linalg
    b, be, p, prev, ref = setup(nonlinear=True)
    baseline = copy.deepcopy(vars(p)); progress = action.Progress()
    def fail(*args, **kwargs): raise KeyboardInterrupt('sparse-' + stage)
    if stage == 'factor': monkeypatch.setattr(linalg, 'splu', fail)
    else: monkeypatch.setattr(linalg, 'splu', lambda *args: SimpleNamespace(solve=fail))
    with pytest.raises(KeyboardInterrupt, match='sparse-' + stage):
        action.transaction(be, p, b, lambda: action.correct(be, p, b, prev, ref, config(),
            progress=progress, tangent_override=([1], 0)))
    assert vars(p) == baseline
    assert progress.attempted_corrections == 1 and progress.completed_corrections == 0
    assert b.used['sparse_factor'] == 1
    assert b.used['sparse_solve'] == (stage == 'solve')
    assert progress.completed_probe_postchecks == 1


@pytest.mark.parametrize('missing', ['gas', 'liquid'])
def test_incomplete_current_bulk_coverage_is_refused(tmp_path, missing):
    b = budget(); be = Backend(b)
    ordinary = be.roundtrip_child
    def incomplete(*args):
        return [v for v in ordinary(*args) if v['mesh'] != missing]
    be.roundtrip_child = incomplete
    with pytest.raises(action.Refusal, match='both current bulk'):
        lifecycle(be, b, inputs(), config(), tmp_path)
    assert be.progress.accepted_steps == 0
    assert be.problems[1].u == [-0.02] and be.problems[1].p == 0.02


@pytest.mark.parametrize('missing', ['strong_velocity_slots', 'fixed_coordinate_slots', 'coupled_globals'])
def test_missing_global_or_pinning_compliance_is_refused(tmp_path, missing):
    b = budget(); be = Backend(b); ordinary = be.compliance
    def incomplete(problem):
        proof = ordinary(problem); del proof['constraints'][missing]
        return proof
    be.compliance = incomplete
    with pytest.raises(action.Refusal, match='compliance is incomplete'):
        lifecycle(be, b, inputs(), config(), tmp_path)
    assert be.progress.accepted_steps == 0


def test_malformed_raw_rms_integrals_are_not_accepted_as_pressure_pass(tmp_path):
    b = budget(); be = Backend(b); ordinary = be.measures
    def wrong(problem, c):
        values = ordinary(problem, c)
        if be.child_phase: values['lower_pressure_squared_integral'] = 1e-4
        return values
    be.measures = wrong
    with pytest.raises(action.Refusal, match='full outlet RMS'):
        lifecycle(be, b, inputs(), config(), tmp_path)
    assert be.progress.accepted_steps == 0


def test_metadata_cli_does_not_preflight_or_admit_native(monkeypatch, capsys):
    monkeypatch.setattr(action, 'prepare', lambda record: {'metadata_checked': True})
    def denied(*args): raise AssertionError('metadata must not enter execution')
    monkeypatch.setattr(action.NativeBackend, 'preflight', denied)
    monkeypatch.setattr(action, 'execute', denied)
    assert action.main(['--policy', '/synthetic/policy.json', '--policy-sha256', 'a' * 64, '--check']) == 0
    result = json.loads(capsys.readouterr().out)
    assert result['native_execution_supported'] is True
    assert result['native_admission'] is result['native_qualified'] is False
    assert result['cache_contract'] == action.CACHE_CONTRACT


def test_native_adapter_uses_ordinary_assembly_only():
    calls = []
    problem = SimpleNamespace(
        ntime_stepper=lambda: 0,
        get_residuals=lambda: calls.append('residual') or [0],
        assemble_jacobian=lambda **kw: calls.append(kw) or ([0], 'copied CSR'))
    backend = action.NativeBackend()
    assert backend.residual(problem) == [0]
    assert backend.jacobian(problem) == ([0], 'copied CSR')
    assert calls == ['residual', {'with_residual': True, 'which_one': '', 'global_csr': True}]


class Stepper:
    def __init__(self, steady=False): self.steady = steady
    def is_steady(self): return self.steady
    def make_steady(self): self.steady = True
    def undo_make_steady(self): self.steady = False


@pytest.mark.parametrize('operation', ['residual', 'jacobian'])
@pytest.mark.parametrize('interrupt', [False, True])
def test_native_stationary_adapter_accepts_unsteady_parent_and_restores_history(operation, interrupt):
    steppers = [Stepper(False), Stepper(True)]
    p = SimpleNamespace(ntime_stepper=lambda: 2, time_stepper_pt=lambda i: steppers[i],
        _azimuthal_mode_param_m=SimpleNamespace(value=0), _get_solved_residual=lambda: '',
        get_arclength_dof_derivative_vector=lambda: [], get_arclength_dof_current_vector=lambda: [],
        get_bifurcation_tracking_mode=lambda: '', history=[[1, 2, 3]], time=8.0, unsteady_steps=15)
    history = copy.deepcopy(p.history)
    def assembled(**kwargs):
        assert all(s.is_steady() for s in steppers)
        if interrupt: raise KeyboardInterrupt('stationary assembly primary')
        return [0] if operation == 'residual' else ([0], 'copied CSR')
    p.get_residuals = assembled; p.assemble_jacobian = assembled
    be = action.NativeBackend(); be.budget = budget()
    be.require_empty(p)  # An unsteady parent is supported before any override.
    if interrupt:
        with pytest.raises(KeyboardInterrupt, match='assembly primary'): getattr(be, operation)(p)
    else: getattr(be, operation)(p)
    assert [s.is_steady() for s in steppers] == [False, True]
    assert p.history == history and p.time == 8.0 and p.unsteady_steps == 15
    assert be.budget.used['hook'] == 4
    be.require_empty(p)


def test_stationary_override_reserves_cleanup_before_mutation_and_retains_primary():
    stepper = Stepper(False)
    p = SimpleNamespace(ntime_stepper=lambda: 1, time_stepper_pt=lambda i: stepper)
    be = action.NativeBackend(); be.budget = budget(hook=1)
    with pytest.raises(action.Refusal, match='cap exhausted'):
        with be.stationary_assembly(p): raise AssertionError('must not enter')
    assert stepper.is_steady() is False
    be.budget = budget()
    def fail_cleanup(): raise OSError('cleanup-stepper')
    stepper.undo_make_steady = fail_cleanup
    with pytest.raises(KeyboardInterrupt, match='primary') as caught:
        with be.stationary_assembly(p): raise KeyboardInterrupt('primary')
    assert any('cleanup-stepper' in note for note in caught.value.__notes__)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    return action.q.record(path)


class PublishingBackend(Backend):
    """Synthetic storage adapter; real ledger/copy/publication, no native codec."""
    def __init__(self, history_length=2):
        super().__init__(None)
        self.history_length = history_length

    def make_problem(self, d):
        problem = super().make_problem(d)
        problem.invariants['history'] = [[float(i) + 0.125] for i in range(self.history_length)]
        problem.invariants['histories'] = problem.invariants['history']
        return problem

    def preflight(self, resources):
        return action.NativeBackend().preflight(resources)

    def signature(self, p):
        return {**super().signature(p), 'layout': ['synthetic-one-dof'], 'bc_cache_marker': 'stationary'}

    def save_case(self, c, path):
        return action.NativeBackend.save_case(self, c, path)

    def save(self, p, path):
        super().save(p, path)
        # Explicit synthetic physical fields; no native cache/factor object.
        record = write_json(path, {'synthetic_physical_state': {'u': p.u, 'p': p.p},
                                  'mesh': 'owned-reference/template.msh', 'bc': 'stationary'})
        self.budget.debit('storage_bytes', Path(record['path']).stat().st_size)

    def state_record(self, path):
        return action.q.record(path)

    def custody(self, inputs):
        return action.NativeBackend.custody(self, inputs)

    def lineage(self, inputs):
        return {role: copy.deepcopy(d['parent']['lineage']) for role, d in inputs.items()}


@pytest.fixture
def published(tmp_path, monkeypatch, capsys, request):
    """Exercise actual main/execute, durable ledger and publication with doubles.

    Source/parent preparation, runtime fences, state codec and signature checking
    are synthetic. This fixture cannot establish native runtime qualification.
    """
    root = tmp_path / 'publication'
    # Model a separate component/output pair while keeping this task's entire
    # fixture inside its authorised non-Git temporary directory.
    component_root = tmp_path / 'synthetic-component'
    component_root.mkdir()
    monkeypatch.setattr(action.q, 'ROOT', component_root)
    attempt = root / 'attempt'
    attempt.mkdir(parents=True)
    output = attempt / 'runtime'
    component = {'head': 'a' * 40, 'commit': 'a' * 40, 'clean': True}
    environment = {'native_core': {'sha256': 'b' * 64}}
    values = inputs()
    for role, item in values.items():
        directory = root / ('parent-' + role)
        state = write_json(directory / 'state.dump', {'mesh': 'template.msh', 'bc': 'stationary'})
        mesh = write_json(directory / 'template.msh', {'synthetic': 'mesh'})
        geo = write_json(directory / 'template.geo_unrolled', {'synthetic': 'geometry'})
        case_record = write_json(directory / 'case.json', item['case'])
        stdout = directory / 'cli.stdout'
        ack = {'synthetic_parent_ack': role}
        stdout.write_text(json.dumps(ack) + '\n')
        cli = write_json(directory / 'cli.json', {'stdout': action.q.record(stdout), 'ack': ack})
        parent_record = write_json(directory / 'parent.json', {'synthetic_parent': role, 'case': case_record})
        item.update(case_record=case_record, parent_record=parent_record,
            candidate={'state': state, 'companions': {'msh': mesh, 'geo_unrolled': geo,
                        'stored_path': 'template.msh'}, 'bc_marker': 'stationary',
                        'parent_root': str(directory)},
            parent={'records': {'cli': cli}, 'lineage': [parent_record]})
    policy = {'schema': action.SCHEMA, 'action_id': 'synthetic-owned-step',
              'arclength': config(k=0), 'parents': {k: v['parent_record'] for k, v in values.items()},
              'attempt': write_json(attempt / 'attempt.json', {'synthetic': True}),
              'output': str(output), 'output_identity': {'mode': 'absent',
                  'parent': action.q.shared.directory_identity(attempt), 'directory': None},
              'source_commit': component['head'], 'pyoomph_commit': action.PIN,
              'native_core_sha256': 'b' * 64,
              'driver_sha256': action.q.runner.sha256_file(action.ROOT / action.DRIVER),
              'work_not_after_utc': '2098-12-31T23:00:00Z', 'not_after_utc': '2098-12-31T23:59:59Z'}
    policy_record = write_json(root / 'policy.json', policy)
    d = {'policy_record': policy_record, 'policy': policy, 'inputs': values,
         'component': component, 'environment': environment}
    caps = dict.fromkeys(action.CAPS, 10**7)
    caps.update(predictor_entry=1, corrector_entry=1, correction_attempt=0)
    # Final durable audit reserves the whole failure/ledger read allowance in
    # addition to the already charged immutable inputs and custody inventories.
    caps['input_bytes'] = 2 * 10**7
    reserve = dict.fromkeys(action.CAPS, 0)
    reserve.update(dict.fromkeys(action.CLEANUP_MINIMA, 1000))
    reservation = {'schema': action.SCHEMA + '/reservation', 'policy': policy_record,
        'whole_allowance_reserved': True, 'caps': caps, 'cleanup_reserve': reserve,
        'decoder_limits': {'max_encoded_bytes': 4096, 'max_decoded_bytes': 8192, 'max_header_bytes': 1024},
        'resources': {'reservation_id': 'synthetic', 'host': 'synthetic', 'cpus': [0], 'memory_bytes': 1024},
        'prior_expenditure': {'original_calls': 3}, 'historical_totals': {'original_calls': 3},
        'failure_storage_bytes': 10**7, 'not_after_utc': policy['not_after_utc']}
    admission = write_json(root / 'admission.json', {'schema': action.SCHEMA + '/admission',
        'policy': policy_record, 'reservation': write_json(root / 'reservation.json', reservation),
        'not_after_utc': policy['not_after_utc']})
    real_parent_contract = action.parent_contract
    real_prepare = action.prepare
    real_execute = action.execute
    monkeypatch.setattr(action, 'prepare', lambda record: d)
    monkeypatch.setattr(action, 'source_contract', lambda *args: None)
    monkeypatch.setattr(action.q.runner, 'component_revision', lambda _: component)
    monkeypatch.setattr(action.q.runner, 'pyoomph_revision', lambda: environment)
    monkeypatch.setattr(action.q, 'runtime_fences', lambda resources: {'synthetic': True})
    monkeypatch.setattr(action.q.runner, 'state_mesh_references', lambda p: [json.loads(p.read_text())['mesh']])
    monkeypatch.setattr(action.q.runner, 'state_bc_cache_marker', lambda p: json.loads(p.read_text())['bc'])
    monkeypatch.setattr(action.q, 'validate_current_signature', lambda *args: None)
    monkeypatch.setattr(action, 'parent_contract', lambda record, source:
        next(v['parent'] for v in values.values() if v['parent_record'] == record))
    monkeypatch.setattr(action.q, 'require_atomic_publication', lambda: {'synthetic': True})
    def publish(fd, temporary, final):
        # Software substitute for kernel RENAME_NOREPLACE, as in existing AZ tests.
        try: os.stat(final, dir_fd=fd)
        except FileNotFoundError: pass
        else: raise FileExistsError(final)
        os.rename(temporary, final, src_dir_fd=fd, dst_dir_fd=fd)
    monkeypatch.setattr(action.q, 'atomic_publish', publish)
    backend = PublishingBackend(history_length=getattr(request, 'param', 2))
    monkeypatch.setattr(action, 'execute', lambda *args, **kw: real_execute(*args, **kw, backend=backend))
    arguments = ['--policy', policy_record['path'], '--policy-sha256', policy_record['sha256'],
                 '--admission', admission['path'], '--admission-sha256', admission['sha256']]
    assert action.main(arguments) == 0
    ack = json.loads(capsys.readouterr().out)
    result = action.q.read_bound(ack['result'])
    monkeypatch.setattr(action, 'parent_contract', real_parent_contract)
    return SimpleNamespace(root=root, output=output, ack=ack, result=result, policy=policy,
        policy_record=policy_record, component=component, backend=backend, arguments=arguments,
        real_prepare=real_prepare, values=values)


def owned_parent_evidence(f, mutation=None):
    wait = {'pid': 456, 'waited_pid': 456, 'exitcode': 0, 'wait_status': 0}
    if mutation == 'nonzero_exit': wait['exitcode'] = 1
    if mutation == 'wrong_wait_pid': wait['waited_pid'] = 457
    if mutation == 'missing_wait_status': wait.pop('wait_status')
    wait_record = write_json(f.root / 'wait.json', wait)
    stdout = f.root / 'producer.stdout'; stdout.write_text(json.dumps(f.ack) + '\n')
    root = {'status': 'CURRENT_AZ_OWNED_PSEUDOARC_WARM_COLD_QUALIFIED',
        'source_commit': f.component['head'], 'result_record': f.ack['result'],
        'case': f.result['case'], 'qualified_current_state': f.result['state'],
        'qualified_companions': f.result['companions'], 'native_wait': wait_record,
        'native_pid': 456, 'native_exitcode': 0, 'publication_ack': f.ack,
        'pyoomph_commit': action.PIN, 'native_core_sha256': 'b' * 64,
        'cache_contract': copy.deepcopy(action.CACHE_CONTRACT), 'successful_process_teardown': True,
        **dict.fromkeys(('all5pass_warm_and_cold', 'warm_cold_state_and_measurements_equal',
            'complete_encoded_coverage_and_current_constraints', 'arclength_constraint_passed',
            'no_contrary_failure_or_pending_artifacts', 'full_current_process_restored'), True)}
    if mutation == 'no_teardown': root['successful_process_teardown'] = False
    if mutation == 'cache_identity_claim':
        root['cache_contract']['native_internal_matrix_factor_cache_identity'] = 'ESTABLISHED'
    if mutation == 'no_root_qualification': root['status'] = 'UNQUALIFIED'
    evidence = {'schema': action.SCHEMA + '/child-parent',
        'root_qualification': write_json(f.root / 'root.json', root), 'result': f.ack['result'],
        'policy': f.policy_record, 'native_wait': wait_record,
        'cli': write_json(f.root / 'cli.json', {'schema': action.SCHEMA + '/producer-cli',
                  'stdout': action.q.record(stdout), 'ack': f.ack})}
    return write_json(f.root / 'parent.json', {'schema': action.SCHEMA + '/parent',
        'kind': action.KIND, 'case': f.result['case'],
        'evidence': write_json(f.root / 'evidence.json', evidence)})


def test_actual_cli_publication_and_own_parent_path_are_complete(published):
    f = published
    assert f.result['native_qualified'] is f.ack['native_qualified'] is False
    assert f.result['artifact_status'] == 'candidate_pending_successful_return_and_process_exit'
    assert f.result['progress']['accepted_steps'] == 0
    assert f.result['progress']['update_status'] == 'QUALIFIED_PENDING_PROCESS_EXIT'
    assert f.ack['cache_contract'] == f.result['cache_contract'] == action.CACHE_CONTRACT
    assert f.ack['publication_receipt']['directory_fsync_completed'] is True
    assert f.backend.problems[1].u == [-0.02] and f.backend.problems[1].p == 0.02
    parent = action.parent_contract(owned_parent_evidence(f), f.component['head'])
    assert parent['state'] == f.result['state']
    assert parent['case']['physics']['ca_in'] == f.result['arclength']['p']
    assert parent['lineage'][-1] == f.policy_record


@pytest.mark.parametrize('mutation', ['nonzero_exit', 'wrong_wait_pid', 'missing_wait_status',
    'no_teardown', 'cache_identity_claim', 'no_root_qualification'])
def test_saved_published_child_requires_root_exit_and_teardown(published, mutation):
    f = published
    with pytest.raises(action.Refusal):
        action.parent_contract(owned_parent_evidence(f, mutation), f.component['head'])


@pytest.mark.parametrize('pending,symlink', [(False, False), (False, True), (True, False), (True, True)])
def test_owned_parent_refuses_completed_or_pending_attempt_failure_even_dangling(published, pending, symlink):
    f = published
    parent = owned_parent_evidence(f)
    name = 'owned-pseudoarc-' + f.policy['action_id'] + '.spent.failure.json'
    path = Path(f.policy['attempt']['path']).parent / ('.' + name + '.pending' if pending else name)
    if symlink: path.symlink_to('absent-failure-target')
    else: path.write_text('{}\n')
    with pytest.raises(action.Refusal, match='spent-side failure'):
        action.parent_contract(parent, f.component['head'])
    assert path.is_symlink() if symlink else path.is_file()


@pytest.mark.parametrize('mutation', ['same_as_reference', 'wrong_digest', 'pde_control'])
def test_owned_parent_rechecks_produced_identity_and_unchanged_pde_controls(published, monkeypatch, mutation):
    f = published
    parent = owned_parent_evidence(f)
    real_read = action.q.read_bound
    changed = copy.deepcopy(f.result['solved_case'])
    if mutation == 'same_as_reference': changed['case_id'] = f.values['reference']['case']['case_id']
    if mutation == 'wrong_digest': changed['case_id'] = 'unbound-identity'
    if mutation == 'pde_control': changed['physics']['bond'] += 0.1
    def read(record):
        value = real_read(record)
        if record == f.result['case']: return changed
        if record == f.ack['result']: return {**value, 'solved_case': changed}
        return value
    monkeypatch.setattr(action.q, 'read_bound', read)
    with pytest.raises(action.Refusal): action.parent_contract(parent, f.component['head'])


@pytest.mark.parametrize('repeat_identity', [False, True])
def test_prepare_chains_owned_parent_and_refuses_equal_input_identity(published, monkeypatch, repeat_identity):
    f = published
    own_record = owned_parent_evidence(f)
    own_parent = action.parent_contract(own_record, f.component['head'])
    previous = copy.deepcopy(f.values['reference'])
    previous['parent'].update(case=previous['case'], case_record=previous['case_record'],
        kind='initial_reconstruction', candidate=previous['candidate'],
        root={'native_core_sha256': 'b' * 64, 'pyoomph_commit': action.PIN})
    if repeat_identity:
        previous['parent']['case']['case_id'] = own_parent['case']['case_id']
    real_contract = action.parent_contract
    def contract(record, source):
        if record == own_record: return real_contract(record, source)
        assert record == previous['parent_record']
        return previous['parent']
    monkeypatch.setattr(action, 'parent_contract', contract)
    monkeypatch.setattr(action.az, 'producer_custody', lambda *args: None)
    monkeypatch.setattr(action, 'protect_custody', lambda *args: None)
    directory = f.root / 'next-attempt'; directory.mkdir()
    policy = copy.deepcopy(f.policy)
    policy.update(action_id='next-tiny-step', parents={'previous': previous['parent_record'], 'reference': own_record},
        output=str(directory / 'runtime'))
    policy['attempt'] = write_json(directory / 'attempt.json', {
        'schema': action.SCHEMA + '/attempt', 'action_id': policy['action_id'],
        'parents': policy['parents'], 'arclength': policy['arclength'], 'output': policy['output'],
        'runner': str(action.ROOT / action.DRIVER), **{k: policy[k] for k in action.q.SOURCE_KEYS}})
    policy['output_identity'] = {'mode': 'absent',
        'parent': action.q.shared.directory_identity(directory), 'directory': None}
    record = write_json(f.root / 'next-policy.json', policy)
    if repeat_identity:
        with pytest.raises(action.Refusal, match='Ca and identity'):
            f.real_prepare(record, component=f.component, environment={})
    else:
        prepared = f.real_prepare(record, component=f.component, environment={})
        assert prepared['inputs']['reference']['parent']['kind'] == action.KIND
        assert prepared['inputs']['reference']['case'] == f.result['solved_case']
        assert prepared['native_admission'] is prepared['native_qualified'] is False
        assert f.result['ordinary_parent_eligible'] is False


@pytest.mark.parametrize('published', [1, 48], indirect=True)
def test_durable_result_keeps_internal_histories_out_and_pending_status(published):
    arc = published.result['arclength']
    assert arc['u']['shape'] == arc['tangent']['u']['shape'] == [1]
    assert len(arc['reference']['sha256']) == 64
    assert 'history' not in json.dumps(arc)
    assert len(json.dumps(arc)) < 1200
    assert len(published.backend.problems[1].invariants['history']) == published.backend.history_length
    assert arc['reference']['shape']['float64_values'] >= published.backend.history_length
    assert published.result['progress']['accepted_steps'] == 0
    assert published.result['progress']['update_status'] == 'QUALIFIED_PENDING_PROCESS_EXIT'


class TinyPinnedLoader:
    """Python-only forwarding model of the pinned load call sites, not a codec."""
    def __init__(self):
        self.events, self.fault = [], None
        self.derivative, self.current = [], []
        self._last_bc_setting = 'stationary'
        self._azimuthal_mode_param_m = SimpleNamespace(value=0)
        self.on_loaded = lambda: None

    def load_state(self, *args, **kwargs):
        return self._load_state(*args, **kwargs)

    def _load_state(self, *args, **kwargs):
        self._define_state_file(SimpleNamespace(save=self.fault == 'write'))
        self._apply_interface_states()
        if self.fault in {'parked', 'parked_mismatch'}:
            self._apply_parked_continuation_data()
        if self._last_bc_setting == 'stationary':
            if self.fault == 'forced':
                self.actions_before_stationary_solve(force_reassign_eqs=False)
            self.actions_before_stationary_solve()
            if self.fault == 'duplicate_stationary':
                self.actions_before_stationary_solve()
        if self.fault == 'nonempty': self.current = [1.0]
        self.on_loaded()
        return True

    def _define_state_file(self, state, **kwargs):
        has_contidata = int(self.fault in {'parked', 'parked_mismatch'})
        if self.fault == 'callback':
            self.unrelated_callback()
        if self.fault == 'reentry':
            self.load_state('tiny')
        if self.fault == 'foreign':
            other = type(self)()
            other._define_state_file(state)
        if not has_contidata:
            self.reset_arc_length_parameters()
            if self.fault == 'duplicate_reset':
                self.reset_arc_length_parameters()

    def unrelated_callback(self):
        self.reset_arc_length_parameters()

    def _apply_parked_continuation_data(self):
        if self.fault == 'parked_mismatch': self.reset_arc_length_parameters()
        else: self._set_dof_direction_arclength([1.0])

    def reset_arc_length_parameters(self):
        self.events.append('reset')
        if self.fault == 'reset_interrupt': raise KeyboardInterrupt('reset-primary')

    def actions_before_stationary_solve(self, force_reassign_eqs=False):
        self.events.append('stationary')
        self.reapply_boundary_conditions()
        self.reapply_boundary_conditions()

    def _set_dof_direction_arclength(self, value):
        raise AssertionError('parked setter must not run')

    def get_arclength_dof_derivative_vector(self):
        self.events.append('empty-derivative')
        return self.derivative

    def get_arclength_dof_current_vector(self):
        self.events.append('empty-current')
        return self.current

    def get_bifurcation_tracking_mode(self): return ''
    def _get_solved_residual(self): return ''
    def initialise(self): pass
    def save_state(self, *args, **kwargs): pass
    def _snapshot_state(self): return b'tiny'
    def get_residuals(self): return []
    def setup_pinning(self): pass
    def reapply_boundary_conditions(self): pass
    def _apply_interface_states(self): pass


class TinyLoadProblem(TinyPinnedLoader):
    pass


def combined_load_guards(be, cls=TinyLoadProblem):
    from contextlib import contextmanager

    @contextmanager
    def enter():
        class Bulk:
            def _define_state_file(self, state, **kwargs): pass
            def unrefine_uniformly(self, *args): pass
            def refine_selected_elements_by_index(self, *args): pass
        class ODE:
            def _define_state_file(self, state, **kwargs): pass
        origins = {name: getattr(cls, name) for name in (
            'load_state', '_load_state', '_define_state_file')}
        be.coverage.define = lambda original, problem, state, **kw: original(problem, state, **kw)
        be.coverage.apply = lambda original, problem: original(problem)
        ms = SimpleNamespace(load_mesh_state=lambda *args: None)
        with action.q.native_guards(cls, (Bulk,), ODE, ms, be), action.guarded(
                cls, be, load_origins=origins):
            yield
    return enter()


def tiny_loaded_backend(monkeypatch):
    be = action.NativeBackend(); be.budget = budget(); be.mode = 'observe'
    be.problem = p = TinyLoadProblem()
    be.coverage = SimpleNamespace(receipts=[], require_bulk_receipts=lambda problem, start:
        [{'mesh': name, 'encoded_record_coverage': True} for name in ('gas', 'liquid')])
    be.verify = lambda *args: p.events.append('verify')
    be.signature = lambda problem: {'tiny': True}
    monkeypatch.setattr(action.az.anchor, 'compatible_signature', lambda *args: None)
    d = {'owned': {'state': {'path': '/synthetic/child.dump'},
                   'msh': {'path': '/synthetic/template.msh'}, 'exchange': {}},
         'parent': {'baseline': {'tiny': True}}}
    p._paper_mesh_template = SimpleNamespace(_get_template=lambda:
        SimpleNamespace(_meshfile='/synthetic/template.msh'))
    monkeypatch.setattr(action.q.runner, 'state_mesh_references', lambda state: ['template.msh'])
    return be, p, d


@pytest.mark.parametrize('route', ['input', 'warm', 'cold'])
def test_combined_guard_load_routes_follow_pinned_hooks_and_sentinel(monkeypatch, route):
    be, p, d = tiny_loaded_backend(monkeypatch)
    before = dict(vars(TinyLoadProblem))
    with combined_load_guards(be):
        if route == 'input': be.load_input(p, d)
        elif route == 'warm': be.roundtrip_child(p, d, '/synthetic/child.dump')
        else: be.load_child(p, d, '/synthetic/child.dump')
    assert p.events == ['reset', 'stationary', 'empty-derivative', 'empty-current', 'verify']
    assert be.budget.used['load_state'] == 1
    assert be.budget.used['load_reset'] == be.budget.used['load_stationary_hook'] == 1
    assert be.mode == 'observe' and not be.budget.denied
    assert dict(vars(TinyLoadProblem)) == before


@pytest.mark.parametrize('fault', ['callback', 'reentry', 'foreign', 'write', 'duplicate_reset',
                                  'duplicate_stationary', 'forced', 'parked', 'parked_mismatch'])
@pytest.mark.parametrize('mode', ['load', 'restore'])
def test_combined_guard_rejects_wrong_internal_call_paths_stickily(monkeypatch, fault, mode):
    be, p, _ = tiny_loaded_backend(monkeypatch); p.fault = fault; be.mode = mode
    with pytest.raises(action.Refusal, match='swallowed'):
        with combined_load_guards(be):
            try: p.load_state('tiny')
            except action.Refusal: pass
    assert be.budget.denied
    with pytest.raises(action.Refusal): be.budget.boundary()
    assert p.events.count('reset') <= 1 and p.events.count('stationary') <= 1


@pytest.mark.parametrize('mode', ['observe', 'predictor', 'corrector', 'construct', 'load', 'restore'])
@pytest.mark.parametrize('hook', ['reset_arc_length_parameters', 'actions_before_stationary_solve'])
def test_combined_guard_direct_hooks_never_gain_load_permission(monkeypatch, mode, hook):
    be, p, _ = tiny_loaded_backend(monkeypatch); be.mode = mode
    with pytest.raises(action.Refusal):
        with combined_load_guards(be): getattr(p, hook)()
    assert be.budget.denied == [hook] and not p.events


@pytest.mark.parametrize('mode', ['load', 'restore'])
def test_combined_guard_requires_empty_before_load_returns(monkeypatch, mode):
    be, p, _ = tiny_loaded_backend(monkeypatch); p.fault = 'nonempty'; be.mode = mode
    with combined_load_guards(be):
        with pytest.raises(action.Refusal, match='nonempty'): p.load_state('tiny')
        p.fault, p.current = None, []
        p.load_state('tiny')  # The failed scope was cleared.
    assert 'verify' not in p.events
    assert be.budget.used['continuation_read'] == 4


@pytest.mark.parametrize('key,expected', [('load_reset', []), ('load_stationary_hook', ['reset'])])
def test_combined_guard_caps_refuse_before_mutator(monkeypatch, key, expected):
    be, p, _ = tiny_loaded_backend(monkeypatch)
    be.budget = budget(**{key: 0}); be.mode = 'load'
    with combined_load_guards(be):
        with pytest.raises(action.Refusal, match='cap exhausted'): p.load_state('tiny')
    assert p.events == expected and be.budget.used[key] == 0


def test_combined_guard_interrupt_clears_scope_and_original_attributes(monkeypatch):
    be, p, _ = tiny_loaded_backend(monkeypatch); be.mode = 'restore'
    before = dict(vars(TinyLoadProblem)); p.fault = 'reset_interrupt'
    with combined_load_guards(be):
        with pytest.raises(KeyboardInterrupt, match='reset-primary'): p.load_state('tiny')
        p.fault = None
        p.load_state('tiny')
    assert p.events.count('reset') == 2 and p.events.count('stationary') == 1
    assert dict(vars(TinyLoadProblem)) == before


def test_load_hook_allowance_counts_all_bounded_lifecycle_loads(monkeypatch):
    d, _, r = admission_fixture(monkeypatch)
    for key in ('load_reset', 'load_stationary_hook'):
        r['caps'][key] = 8 + config(k=1)['max_corrections']
    action.admission_for({'path': '/synthetic/admission.json'}, d)
    r['caps']['load_reset'] -= 1
    with pytest.raises(action.Refusal, match='bounded load hook allowance'):
        action.admission_for({'path': '/synthetic/admission.json'}, d)


class GuardedLifecycleBackend(Backend):
    """Synthetic fields/codec; every lifecycle load uses the combined guards."""
    def __init__(self, b, *, nonlinear):
        super().__init__(b, nonlinear=nonlinear)
        self.load_trace = []
        self.coverage = SimpleNamespace(receipts=[])

    def make_problem(self, d):
        problem = TinyLoadProblem()
        vars(problem).update(vars(super().make_problem(d)))
        return problem

    def require_empty(self, problem):
        action.NativeBackend.require_empty(self, problem)

    @contextmanager
    def session(self, d, output, b):
        assert b is self.budget
        b.debit('construct')
        self.problem = problem = self.make_problem(d)
        self.problems.append(problem)
        self.mode = 'construct'
        attributes = dict(vars(TinyLoadProblem))
        try:
            with combined_load_guards(self):
                problem.initialise()
                self.mode = 'observe'
                yield problem
        finally:
            self.problem, self.mode = None, 'observe'
            assert dict(vars(TinyLoadProblem)) == attributes
            self.fail('teardown')

    def guarded_load(self, problem, route, raw=None):
        self.mode = 'restore' if route == 'restore' else 'load'
        before = {key: self.budget.used[key] for key in ('load_reset', 'load_stationary_hook')}
        callback = problem.on_loaded
        def fields():
            if raw is not None:
                vars(problem).clear()
                vars(problem).update(copy.deepcopy(raw))
        problem.on_loaded = fields
        try:
            problem.load_state('synthetic-fields-only')
        finally:
            problem.on_loaded, self.mode = callback, 'observe'
        assert all(self.budget.used[key] == value + 1 for key, value in before.items())
        self.load_trace.append((route, self.budget.cleaning, len(self.budget.frames)))
        return [{'mesh': name, 'encoded_record_coverage': True} for name in ('gas', 'liquid')]

    def load_input(self, problem, d):
        return self.guarded_load(problem, 'input')

    def restore(self, problem, saved):
        self.budget.debit('restore')
        self.guarded_load(problem, 'restore', saved['raw'])

    def roundtrip_child(self, problem, d, state):
        return self.guarded_load(problem, 'warm', self.saved[str(state)])

    def load_child(self, problem, d, state):
        return self.guarded_load(problem, 'cold', self.saved[str(state)])


class LoadPeakBudget(action.Budget):
    """Observe actual frame entries without changing reservation enforcement."""
    def __init__(self, caps, reserve):
        super().__init__(caps, reserve, sink=lambda event: None, boundary=lambda cleaning: None)
        self.load_peaks = []

    @contextmanager
    def protect_cleanup(self):
        self.load_peaks.append({key: self.used[key] + self.reserve[key]
            + sum(frame['remaining'][key] for frame in self.frames)
            for key in ('load_reset', 'load_stationary_hook')})
        with super().protect_cleanup():
            yield


@pytest.mark.parametrize('hook', ['load_reset', 'load_stationary_hook'])
@pytest.mark.parametrize('k,reserve,bound', [
    (0, 1, 8), (0, 2, 9), (1, 1, 9), (1, 2, 10), (1, 6, 16), (2, 6, 17)])
def test_declared_load_reserve_full_lifecycle_and_refusal_before_claim(
        monkeypatch, tmp_path, hook, k, reserve, bound):
    d, _, reservation = admission_fixture(monkeypatch)
    cfg = config(k=k, ds=0.001 if k == 1 else 0.1)
    d['policy']['arclength'] = cfg
    reservation['caps']['correction_attempt'] = k
    for key in ('load_reset', 'load_stationary_hook'):
        reservation['caps'][key] = 8 + k
    reservation['cleanup_reserve'][hook] = reserve
    reservation['caps'][hook] = bound
    record = {'path': '/synthetic/admission.json'}
    _, admitted = action.admission_for(record, d)
    b = LoadPeakBudget(admitted['caps'], admitted['cleanup_reserve'])
    be = GuardedLifecycleBackend(b, nonlinear=k > 0)
    parents = inputs() if k == 0 else {
        'previous': {'case': case(-0.01, 'previous'), 'u': [-0.1]},
        'reference': {'case': case(0.0), 'u': [0.0]}}
    original = copy.deepcopy(parents)
    result = lifecycle(be, b, parents, cfg, tmp_path)
    assert result['progress']['completed_corrections'] == k
    assert result['progress']['completed_probe_postchecks'] == k
    assert b.used['parameter_probe'] == b.used['sparse_factor'] == k
    assert b.used['load_state'] == 8 + k
    assert b.used['load_reset'] == b.used['load_stationary_hook'] == 8 + k
    assert max(peak[hook] for peak in b.load_peaks) == bound
    assert be.load_trace == [
        ('input', False, 0), ('restore', True, 1),
        ('input', False, 0), ('restore', True, 1),
        *[('restore', True, 2) for _ in range(k)],
        ('warm', False, 1), ('restore', True, 1),
        ('cold', False, 0), ('restore', True, 1)]
    assert be.released == 4 + k and not b.frames and not b.denied
    assert parents == original
    assert be.problems[0].case == original['previous']['case']
    assert be.problems[0].u == original['previous']['u']
    assert be.problems[1].case == original['reference']['case']
    assert be.problems[1].u == original['reference']['u']
    assert result['checks']['warm'] == result['checks']['cold']
    assert result['restoration']['reference']['full_current_process_restored'] is True
    assert result['restoration']['cold']['full_current_process_restored'] is True
    assert result['progress']['accepted_steps'] == 0 and result['native_qualified'] is False

    # The same policy, one hook slot below its declared-reserve bound, must
    # stop execute at admission before preflight, allocation or a spent claim.
    reservation['caps'][hook] = bound - 1
    reached = []
    def forbidden(*args, **kwargs):
        reached.append(True)
        raise AssertionError('underfunded admission reached preflight or spent claim')
    monkeypatch.setattr(action, 'prepare', lambda value: d)
    monkeypatch.setattr(action, 'check_command', lambda *args: None)
    monkeypatch.setattr(action.DurableBudget, 'claim_once', forbidden)
    monkeypatch.setattr(action.q, 'require_atomic_publication', forbidden)
    with pytest.raises(action.Refusal, match='bounded load hook allowance'):
        action.execute(d, record, command=[], backend=SimpleNamespace(preflight=forbidden))
    assert reached == []


@pytest.mark.parametrize('mode', ['observe', 'predictor', 'corrector', 'construct'])
def test_combined_guard_load_requires_load_or_restore_mode(monkeypatch, mode):
    be, p, _ = tiny_loaded_backend(monkeypatch); be.mode = mode
    with pytest.raises(action.Refusal):
        with combined_load_guards(be): p.load_state('tiny')
    assert be.budget.denied == ['_load_state'] and not p.events
