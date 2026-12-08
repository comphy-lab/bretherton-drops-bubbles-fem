"""Software-only contracts on tiny, exclusively owned manufactured storage.

No native certification, native conformance or numerical evidence is claimed.
"""
from __future__ import annotations

import hashlib
import importlib.abc
import struct
import sys
from types import SimpleNamespace

import pytest


class NoNative(importlib.abc.MetaPathFinder):
    attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"pyoomph", "_pyoomph", "mpi4py", "gmsh"}:
            self.attempts.append(fullname)
            raise AssertionError("native import forbidden: " + fullname)


BLOCKER = NoNative()
assert not any(name.split(".")[0] in {"pyoomph", "_pyoomph", "mpi4py", "gmsh"}
               for name in sys.modules)
sys.meta_path.insert(0, BLOCKER)
from runners import paper_current_az_arclength_step as owned
from runners import paper_pressure_cache_transaction as cache


@pytest.fixture(scope="module", autouse=True)
def software_only(request):
    assert request.session.testscollected == 8
    yield
    assert not BLOCKER.attempts
    assert not any(name.split(".")[0] in {"pyoomph", "_pyoomph", "mpi4py", "gmsh"}
                   for name in sys.modules)
    sys.meta_path.remove(BLOCKER)


def bits(value):
    return struct.pack("!d", value)


def limits(**changes):
    values = dict(max_elements=2, max_certificates=6, max_metadata_visits=1000,
                  max_scalar_reads=100, max_scalar_writes=3, max_saved_scalars=24)
    return cache.Limits(**(values | changes))


class Data:
    """Lists own every scalar; no pointer sharing or native wrappers exist."""

    def __init__(self, values):
        self.values = [[float(value), float(value) + 10.0] for value in values]

    def nvalue(self):
        return len(self.values)

    def ntstorage(self):
        return 2

    def value_at_t(self, t, component):
        return self.values[component][t]


class Node(Data):
    def __init__(self, index, pressure):
        super().__init__([1.0, 2.0, 3.0, pressure])
        self.equation = 100 + index if index < 3 else -1
        self.position = Data([float(index), 0.0])
        self.writes = []
        self.fail_restore = False

    def ndim(self):
        return 2

    def is_hanging(self, index=-1):
        return False

    def is_a_copy(self):
        return False

    def is_obsolete(self):
        return False

    def is_pinned(self, component):
        # phi is a physical pin, including at non-pressure-field nodes.
        return component == 2 or (component == 3 and self.equation < 0)

    def eqn_number(self, component):
        return self.equation if component == 3 else -1 if component == 2 else 200 + component

    def variable_position_pt(self):
        return self.position

    def set_value(self, component, value):
        self.writes.append((component, bits(value)))
        assert component == 3, "the helper may write only current pressure caches"
        if self.fail_restore:
            raise OSError("manufactured restoration fault")
        self.values[component][0] = value


class Triangle:
    def __init__(self):
        self.nodes = tuple(Node(i, value) for i, value in enumerate((2, 6, 10, -0.0, 17, 0.0)))
        self.members = [(node, 3) for node in self.nodes[:3]] + [(None, -1)] * 3
        self.kind, self.count = 9, 6

    def dim(self):
        return 2

    def get_meshio_type_index(self):
        return self.kind

    def nnode(self):
        return self.count

    def node_pt(self, local):
        return self.nodes[local]

    def get_field_data_list(self, name, dense):
        assert name == "pressure" and dense is True
        return self.members

    def get_nodal_index_by_name(self, node, name):
        assert name == "pressure" and any(node is item for item in self.nodes)
        return 3


class Budget:
    def __init__(self):
        self.calls = []

    def debit(self, name, count=1):
        self.calls.append((name, count))


class ManufacturedBackend(owned.NativeBackend):
    """Only signature/process inputs are doubles; the full guard is inherited."""

    max_history_values_per_pass = 128

    def __init__(self, triangle):
        self.triangle, self.budget = triangle, Budget()

    def signature(self, problem):
        nodes = self.triangle.nodes
        pins = [(i, k) for i, node in enumerate(nodes) for k in range(node.nvalue())
                if node.is_pinned(k)]
        raw = b"".join(bits(nodes[i].value_at_t(0, k)) for i, k in pins)
        raw += b"".join(bits(node.position.value_at_t(0, k)) for node in nodes for k in range(2))
        return {"layout": [(id(node), node.nvalue()) for node in nodes], "actual_pins": pins,
                "time": [node.ntstorage() for node in nodes],
                "arrays": {"pinned_values_with_positions": hashlib.sha256(raw).hexdigest(),
                           "positional_dof_mask": [True] * 12}}

    def process_record(self, problem):
        return {"parameters": {"Ca_in": 0.25}, "mode": "manufactured"}


def fixture():
    triangle = Triangle()
    backend = ManufacturedBackend(triangle)
    handler = object()
    mesh = SimpleNamespace(nodes=lambda: triangle.nodes, elements=lambda: [])
    problem = SimpleNamespace(
        _meshdict={"liquid": mesh}, _interfacemeshes=[],
        _azimuthal_mode_param_m=SimpleNamespace(value=0),
        get_arclength_dof_derivative_vector=lambda: [],
        get_arclength_dof_current_vector=lambda: [],
        get_bifurcation_tracking_mode=lambda: "", _get_solved_residual=lambda: "",
        assembly_handler_pt=lambda: handler, case={"physics": {"ca_in": 0.25}})
    before = {"invariants": backend.invariant_record(problem)}
    checks = []

    def invariant():
        checks.append(True)
        backend.check_invariants(problem, before)

    def run(action, **bounds):
        return cache._exclusive_storage_software_transaction(
            (triangle,), action, invariant, limits=limits(**bounds))

    def refresh():
        # Independent manufactured writer: explicit expected values, no helper
        # stencils or averaging function are reused as the test oracle.
        for local, value in ((3, 4.0), (4, 8.0), (5, 6.0)):
            triangle.nodes[local].values[3][0] = value

    return triangle, backend, problem, before, checks, run, refresh


def test_exact_signed_zero_restoration_once_and_original_full_invariant():
    triangle, backend, problem, before, checks, run, refresh = fixture()
    answer, entered = object(), []

    def action():
        entered.append(True)
        refresh()
        return answer

    assert run(action) is answer
    assert entered == checks == [True]
    assert bits(triangle.nodes[3].values[3][0]) == bits(-0.0)
    assert bits(triangle.nodes[5].values[3][0]) == bits(0.0)
    assert sum(len(n.writes) for n in triangle.nodes) == 3
    assert backend.invariant_record(problem) == before["invariants"]
    assert ManufacturedBackend.check_invariants is owned.NativeBackend.check_invariants
    assert ManufacturedBackend.invariant_record is owned.NativeBackend.invariant_record
    assert ManufacturedBackend.history_record is owned.NativeBackend.history_record


def test_physical_phi_pin_change_reaches_original_guard_without_repair():
    triangle, _, _, _, checks, run, refresh = fixture()

    def action():
        refresh()
        triangle.nodes[3].values[2][0] = 99.0

    with pytest.raises(owned.Refusal, match="history/pins/layout"):
        run(action)
    assert checks == [True]
    assert triangle.nodes[3].values[2][0] == 99.0
    assert bits(triangle.nodes[3].values[3][0]) == bits(-0.0)


def test_wrong_derived_mean_is_not_written_back_or_accepted():
    triangle, _, _, _, checks, run, refresh = fixture()

    def action():
        refresh()
        triangle.nodes[4].values[3][0] = 8.5

    with pytest.raises(cache.Refusal, match="ordered master mean") as caught:
        run(action)
    assert checks == [True]
    assert not any(n.writes for n in triangle.nodes)
    assert "original full invariant failed" in " ".join(caught.value.__notes__)


def test_changed_master_identity_equation_and_value_fail_before_restoration():
    triangle, _, _, _, checks, run, refresh = fixture()

    def action():
        refresh()
        # Replacing an otherwise identical wrapper must not inherit eligibility.
        replacement = Node(0, 3.0)
        replacement.equation = 999
        triangle.nodes = (replacement,) + triangle.nodes[1:]
        triangle.members[0] = (replacement, 3)

    with pytest.raises(cache.Refusal, match="identities/equations/structure"):
        run(action)
    assert checks == [True]
    assert not any(n.writes for n in triangle.nodes)


def test_field_member_and_unknown_node_cannot_become_targets():
    triangle = Triangle()
    triangle.members[3] = (triangle.nodes[3], 3)
    with pytest.raises(cache.Refusal, match="target belongs"):
        cache.inspect_pressure_candidates((triangle,), limits=limits())
    triangle.members[3] = (None, -1)
    # A base Data wrapper supplies no Node-only hanging/copy certificate.
    triangle.nodes[3].is_a_copy = None
    with pytest.raises(cache.Refusal, match="unsupported public metadata"):
        cache.inspect_pressure_candidates((triangle,), limits=limits())
    assert not any(n.writes for n in triangle.nodes)


def test_native_gate_topology_and_helper_bounds_refuse_before_action():
    triangle = Triangle()
    entered = []
    with pytest.raises(cache.CertificationUnavailable, match="scalar alias"):
        cache.run_native_pressure_action((triangle,), lambda: entered.append(True),
                                         lambda: None, limits=limits())
    triangle.kind, triangle.count = 99, 7
    with pytest.raises(cache.Refusal, match="six-node"):
        cache.inspect_pressure_candidates((triangle,), limits=limits())
    triangle.kind, triangle.count = 9, 6
    with pytest.raises(cache.Refusal, match="scalar_reads"):
        cache._exclusive_storage_software_transaction(
            (triangle,), lambda: entered.append(True), lambda: None,
            limits=limits(max_scalar_reads=1))
    with pytest.raises(cache.Refusal, match="integer limit"):
        limits(max_scalar_writes=True)
    assert entered == [] and not any(n.writes for n in triangle.nodes)


def test_cache_history_is_neither_repaired_nor_excluded():
    triangle, _, _, _, checks, run, refresh = fixture()

    def action():
        refresh()
        triangle.nodes[3].values[3][1] = -123.0

    with pytest.raises(cache.Refusal, match="stored history changed") as caught:
        run(action)
    assert checks == [True] and triangle.nodes[3].values[3][1] == -123.0
    assert not any(n.writes for n in triangle.nodes)
    assert "original full invariant failed" in " ".join(caught.value.__notes__)


def test_action_and_partial_restore_faults_never_emit_success():
    triangle, _, _, _, checks, run, refresh = fixture()
    primary = KeyboardInterrupt("manufactured action fault")

    def action():
        refresh()
        raise primary

    with pytest.raises(KeyboardInterrupt) as caught:
        run(action)
    assert caught.value is primary and checks == [True]
    assert bits(triangle.nodes[3].values[3][0]) == bits(-0.0)
    # A new independent action with a setter fault must still reach the guard.
    ordered = sorted(triangle.nodes[3:], key=id)
    for node in ordered:
        node.writes.clear()
    ordered[1].fail_restore = True
    with pytest.raises(OSError, match="restoration fault") as caught:
        run(refresh)
    assert checks == [True, True]
    assert [len(node.writes) for node in ordered] == [1, 1, 0]
    assert "original full invariant failed" in " ".join(caught.value.__notes__)
