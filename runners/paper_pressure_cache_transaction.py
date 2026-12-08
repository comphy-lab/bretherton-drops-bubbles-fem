"""Partial prototype for restoring derived current pressure storage.

Public inspection produces candidates, never a storage certificate. Native
execution is deliberately unavailable: field membership and Python object
identity do not prove exclusive ownership of the underlying double storage.
The private transaction kernel has that additional precondition and is tested
only with manufactured, exclusively owned storage. It has no native caller.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, fields


class Refusal(RuntimeError):
    """The narrowly supported contract could not be established."""


class CertificationUnavailable(Refusal):
    """Public field membership is insufficient to prove scalar ownership."""


@dataclass(frozen=True)
class Limits:
    """Independent per-call bounds; the owner's invariant has its own budget."""

    max_elements: int
    max_certificates: int
    max_metadata_visits: int
    max_scalar_reads: int
    max_scalar_writes: int
    max_saved_scalars: int

    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            if type(value) is not int or value <= 0:
                raise Refusal("positive finite integer limit required: " + item.name)


class _Meter:
    def __init__(self, limits):
        if type(limits) is not Limits:
            raise Refusal("explicit helper limits required")
        self.limits = limits
        self.used = dict(metadata_visits=0, scalar_reads=0, scalar_writes=0)

    def require(self, resource, amount):
        if self.used[resource] + amount > getattr(self.limits, "max_" + resource):
            raise Refusal("helper limit exhausted: " + resource)

    def charge(self, resource, amount=1):
        self.require(resource, amount)
        self.used[resource] += amount

    def metadata(self, obj, name, *args):
        self.charge("metadata_visits")
        method = getattr(obj, name, None)
        if not callable(method):
            raise Refusal("unsupported public metadata method: " + name)
        return method(*args)

    def read(self, node, component, history):
        self.charge("scalar_reads")
        value = node.value_at_t(history, component)
        if type(value) is not float or not math.isfinite(value):
            raise Refusal("finite binary64 storage required")
        return struct.pack("!d", value)


@dataclass(frozen=True, eq=False)
class Candidate:
    """One element incidence, retaining wrappers without claiming native identity."""

    element: object
    local_node: int
    node: object
    component: int
    masters: tuple


@dataclass(frozen=True)
class _Inspection:
    candidates: tuple
    structure: tuple
    # Actual wrappers are retained throughout comparisons; id reuse is excluded.
    nodes: tuple
    shapes: tuple


def _integer(value, role, minimum=0):
    if type(value) is not int or value < minimum:
        raise Refusal("invalid " + role)
    return value


def _inspect(elements, meter):
    if type(elements) is not tuple or not 0 < len(elements) <= meter.limits.max_elements:
        raise Refusal("bounded nonempty element tuple required")
    candidates, structure, retained, shapes = [], [], [], []
    seen_elements = set()
    for element in elements:
        if id(element) in seen_elements:
            raise Refusal("duplicate element incidence")
        seen_elements.add(id(element))
        dimension = meter.metadata(element, "dim")
        kind = meter.metadata(element, "get_meshio_type_index")
        count = meter.metadata(element, "nnode")
        # The enriched seven-node family has a distinct native type. It needs
        # a separate topology contract rather than a guessed export-code alias.
        if (type(dimension) is not int or dimension != 2 or type(kind) is not int
                or kind != 9 or type(count) is not int or count != 6):
            raise Refusal("only six-node two-dimensional type-9 triangles are inspected")
        nodes = tuple(meter.metadata(element, "node_pt", i) for i in range(count))
        if any(n is None for n in nodes) or len({id(n) for n in nodes}) != count:
            raise Refusal("unknown or aliased local node wrappers")
        members = meter.metadata(element, "get_field_data_list", "pressure", True)
        if type(members) not in (tuple, list) or len(members) != count:
            raise Refusal("unknown dense pressure membership")
        components = []
        for i, pair in enumerate(members):
            if type(pair) not in (tuple, list) or len(pair) != 2:
                raise Refusal("invalid pressure membership pair")
            data, component = pair
            if i < 3:
                if data is not nodes[i]:
                    raise Refusal("field Data/Node wrapper identity is unestablished")
                components.append(_integer(component, "pressure component"))
            elif data is not None or type(component) is not int or component != -1:
                raise Refusal("target belongs to the pressure field or membership is unknown")
        if len(set(components)) != 1:
            raise Refusal("inconsistent pressure component")
        component = components[0]
        node_records = []
        for i, node in enumerate(nodes):
            nv = _integer(meter.metadata(node, "nvalue"), "value count", 1)
            nt = _integer(meter.metadata(node, "ntstorage"), "history depth", 1)
            nd = meter.metadata(node, "ndim")
            named = meter.metadata(element, "get_nodal_index_by_name", node, "pressure")
            if (type(nd) is not int or nd != 2 or component >= nv
                    or type(named) is not int or named != component):
                raise Refusal("unsupported nodal pressure storage")
            # The -1 overload tests geometric hanging only. Exclude value-slot
            # hanging as well, including in other fields on the same node.
            meter.require("metadata_visits", nv + 3)
            flags = ((meter.metadata(node, "is_hanging", -1),)
                     + tuple(meter.metadata(node, "is_hanging", k) for k in range(nv))
                     + (meter.metadata(node, "is_a_copy"),
                        meter.metadata(node, "is_obsolete")))
            if any(type(flag) is not bool or flag for flag in flags):
                raise Refusal("hanging/copy/obsolete or unknown node is ineligible")
            pinned = meter.metadata(node, "is_pinned", component)
            equation = meter.metadata(node, "eqn_number", component)
            if type(pinned) is not bool or type(equation) is not int:
                raise Refusal("unknown equation metadata")
            if (i < 3 and (pinned or equation < 0)) or (i >= 3 and (not pinned or equation >= 0)):
                raise Refusal("free vertex masters and pinned non-field targets required")
            node_records.append((id(node), nv, nt, nd, component, pinned, equation, flags))
            retained.append(node)
            shapes.append((node, component, nt))
        structure.append((id(element), dimension, kind, count, tuple(node_records)))
        for local, master_indices in ((3, (0, 1)), (4, (1, 2)), (5, (0, 2))):
            if len(candidates) >= meter.limits.max_certificates:
                raise Refusal("candidate incidence limit exhausted")
            candidates.append(Candidate(element, local, nodes[local], component,
                                        tuple(nodes[i] for i in master_indices)))
    # Every incidence in this supplied inventory is checked. Completeness of
    # that inventory and cross-role/native scalar aliases remain unproved.
    return _Inspection(tuple(candidates), tuple(structure), tuple(retained), tuple(shapes))


def inspect_pressure_candidates(elements, *, limits):
    """Read bounded public field membership; never authorise a storage write."""
    return _inspect(elements, _Meter(limits)).candidates


def run_native_pressure_action(elements, action, check_invariants, *, limits):
    """Refuse before the action: no native scalar-ownership certificate exists.

    There is deliberately no caller assertion or opt-in boolean that can turn
    these candidates into permission to modify native storage.
    """
    inspect_pressure_candidates(elements, limits=limits)
    raise CertificationUnavailable(
        "native scalar alias ownership, complete incidence and constraint identity "
        "are unproved; candidates cannot authorise restoration")


def _ordered_mean(master_bits):
    value = 0.0
    for bits in master_bits:
        value += struct.unpack("!d", bits)[0]
    value /= len(master_bits)
    if not math.isfinite(value):
        raise Refusal("derived mean is nonfinite")
    return struct.pack("!d", value)


def _exclusive_storage_software_transaction(elements, action, check_invariants, *, limits):
    """Software-only kernel; EXCLUSIVE storage is an external precondition.

    No native path calls this function. Supplied elements must form a complete
    manufactured inventory, with no scalar alias across distinct node/component
    pairs, additional constraints or unlisted incidences. Public candidate
    inspection cannot establish those preconditions on native storage.

    The caller supplies its unchanged full invariant as a zero-argument closure
    over its original baseline. It is always called after an entered action,
    including on action, validation or restoration faults. Owner cleanup remains
    responsible for any invalid update or partial restoration.
    """
    meter = _Meter(limits)
    inspected = _inspect(elements, meter)
    slots = {}
    for node, component, nt in inspected.shapes:
        key = (id(node), component)
        if key in slots and slots[key][2] != nt:
            raise Refusal("inconsistent repeated storage metadata")
        slots[key] = (node, component, nt)
    targets = {(id(c.node), c.component) for c in inspected.candidates}
    masters = {(id(n), c.component) for c in inspected.candidates for n in c.masters}
    if targets & masters:
        raise Refusal("target aliases a field member in another incidence")
    total = sum(nt for _, _, nt in slots.values())
    if total > limits.max_saved_scalars:
        raise Refusal("saved scalar limit exhausted")
    # Reserve a complete valid path before entering the action. These helper
    # counters neither replace nor debit the owner's invariant/assembly counters.
    meter.require("metadata_visits", 2 * meter.used["metadata_visits"])
    meter.require("scalar_reads", 3 * total)
    meter.require("scalar_writes", len(targets))
    before = {key: tuple(meter.read(node, component, t) for t in range(nt))
              for key, (node, component, nt) in slots.items()}
    primary = None
    result = None
    try:
        result = action()
    except BaseException as error:
        primary = error
    try:
        after_inspection = _inspect(elements, meter)
        if after_inspection.structure != inspected.structure:
            raise Refusal("storage identities/equations/structure changed")
        # Stream the comparison: do not allocate a second history snapshot.
        current = {}
        for key, (node, component, nt) in slots.items():
            for t in range(nt):
                bits = meter.read(node, component, t)
                if t:
                    if bits != before[key][t]:
                        raise Refusal("stored history changed")
                elif key in masters:
                    if bits != before[key][0]:
                        raise Refusal("pressure master changed")
                else:
                    current[key] = bits
        for candidate in inspected.candidates:
            key = (id(candidate.node), candidate.component)
            if current[key] != before[key][0]:
                expected = _ordered_mean(tuple(
                    before[(id(n), candidate.component)][0] for n in candidate.masters))
                if current[key] != expected:
                    raise Refusal("changed cache does not equal the ordered master mean")
        # Validate the entire batch before the first write. No history, master,
        # physical pin, position or full pinned vector is ever rewritten.
        for key in sorted(targets):
            if current[key] != before[key][0]:
                node, component, _ = slots[key]
                meter.charge("scalar_writes")
                node.set_value(component, struct.unpack("!d", before[key][0])[0])
        if _inspect(elements, meter).structure != inspected.structure:
            raise Refusal("restoration changed storage metadata")
        for key, (node, component, nt) in slots.items():
            for t in range(nt):
                if meter.read(node, component, t) != before[key][t]:
                    raise Refusal("restoration of current caches changed protected storage")
    except BaseException as error:
        if primary is None:
            primary = error
        else:
            primary.add_note("pressure cache transaction failed: " + repr(error))
    try:
        check_invariants()
    except BaseException as error:
        if primary is None:
            primary = error
        else:
            primary.add_note("original full invariant failed: " + repr(error))
    if primary is not None:
        raise primary
    return result
