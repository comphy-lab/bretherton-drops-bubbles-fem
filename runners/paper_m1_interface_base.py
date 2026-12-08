"""Private, getter-only CONDITIONAL interface BASE velocity candidate.

No native imports or lifecycle. Caller supplies qualified live objects, excludes
C1 reductions since construction, and owns preservation/lifetime/state/control
proof. Held Python wrapper `is` identity follows frozen R1, not a native alias
proof. Bulk basis NOT_PROVED; physical qualification NOT_EVALUATED.

Budgets count logical units, not Python/native heap or RSS. All caps are mandatory.
Native variable returns reserve caller-qualified maxima BEFORE entry; this cannot
limit an erroneous native allocator. Native return-size contracts need admission.
"""
import hashlib
import json
import math
import operator

SCHEMA = "herrada-current-m1-search-fixed-two-pass-v1/interface-map"
FIELDS = ("velocity_x", "velocity_y", "velocity_phi")
COUNTERS = ("metadata", "getters", "return_items", "records", "values", "bytes")
LIMITS = ("paths", "elements", "nodes", "mesh_nodes", "fields", "masters", "nvalue", "depth", "string_bytes")
APPLICABILITY = "interface-only CONDITIONAL on caller-qualified state and preserved incidence; bulk basis NOT_PROVED; physical qualification NOT_EVALUATED"


class Refusal(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Refusal(message)


def integer(x, name, maximum=None):
    require(type(x) is int and x >= 0 and (maximum is None or x <= maximum), name)
    return x


def real(x, name):
    require(type(x) in (float, int) and type(x) is not bool, name)
    try:
        y = float(x)
    except OverflowError as exc:
        raise Refusal(name) from exc
    require(math.isfinite(y), name)
    return y


class Budget:
    """Atomic predebits; failed reservations consume nothing. Single capture use.

    metadata: each inspected JSON tree token or registry/key/node/field/edge step.
    getters: one before attribute lookup/call; attempts starts only after debit.
    return_items: reserved scalar/pointer slots, including unused maximum slots.
    records/values: one per emitted dict/list and one per emitted scalar occurrence.
    bytes: logical UTF-8 JSON input/output bytes plus native-return reservations.
    Return reservation = 64*items + string_bytes*strings (conservative protocol
    allowance, NOT allocator memory). Output JSON is ASCII canonical encoding.
    records/values/bytes include nested occurrences again at each emitted parent;
    deliberately conservative, deterministic, never refunded. Counters excluded
    from returned payload: inspect Budget.receipt() separately, no recursive bill.
    """
    def __init__(self, caps):
        require(type(caps) is dict and set(caps) == set(COUNTERS), "budget keyset")
        self.caps = {k: integer(caps[k], "budget exact nonnegative integers") for k in COUNTERS}
        self.used = dict.fromkeys(COUNTERS, 0)
        self.attempted = self.completed = self.failed = 0
        self.started = False

    def debit(self, **amounts):
        for k, amount in amounts.items():
            require(k in self.caps, "budget unknown counter")
            integer(amount, "budget debit integer")
            require(self.used[k] + amount <= self.caps[k], "budget exceeded: " + k)
        for k, amount in amounts.items():
            self.used[k] += amount

    def receipt(self):
        return {"caps": dict(self.caps), "used": dict(self.used),
                "remaining": {k: self.caps[k]-self.used[k] for k in COUNTERS},
                "attempted": self.attempted, "completed": self.completed,
                "failed": self.failed}


def _tree(obj, budget, limits, *, output=False, max_depth=63):
    """Bounded exact built-in JSON tree only; no arbitrary iterators/subclasses."""
    active = set()
    def visit(x, depth):
        require(depth <= max_depth, "metadata tree depth")
        budget.debit(metadata=1)
        if type(x) in (dict, list):
            require(id(x) not in active, "metadata tree cycle")
            # A length check precedes traversal, including oversized hostile input.
            require(len(x) <= budget.caps["metadata"]-budget.used["metadata"], "metadata shape ceiling")
            if output:
                budget.debit(records=1)
            active.add(id(x))
            if type(x) is dict:
                for k, value in x.items():
                    require(type(k) is str, "metadata string key")
                    visit(k, depth+1)
                    visit(value, depth+1)
            else:
                for value in x:
                    visit(value, depth+1)
            active.remove(id(x))
        else:
            if type(x) is str:
                require(len(x) <= limits["string_bytes"], "metadata string ceiling")
                try:
                    string_bytes = len(x.encode("utf-8"))
                except UnicodeEncodeError as exc:
                    raise Refusal("metadata invalid string") from exc
                require(string_bytes <= limits["string_bytes"], "metadata UTF8 ceiling")
            elif type(x) is int:
                require(-(1 << 63) <= x < (1 << 63), "metadata integer range")
            elif type(x) is float:
                require(math.isfinite(x), "metadata nonfinite")
            else:
                require(x is None or type(x) is bool, "metadata JSON type")
            if output:
                budget.debit(values=1)
    visit(obj, 0)
    # iterencode operates only on bounded, already checked built-in containers.
    digest = hashlib.sha256()
    for chunk in json.JSONEncoder(sort_keys=True, separators=(",", ":"), allow_nan=False).iterencode(obj):
        budget.debit(bytes=len(chunk))  # ensure_ascii=True: one byte per character.
        digest.update(chunk.encode("ascii"))
    return digest.hexdigest()


def _r1_digest(obj, budget):
    """Hash the checked tree in the frozen R1 publication encoding, not compact JSON."""
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True, indent=2, allow_nan=False)
    for chunk in encoder.iterencode(obj):
        budget.debit(bytes=len(chunk))  # Default ensure_ascii=True, also under UTF-8.
        digest.update(chunk.encode("utf-8"))
    budget.debit(bytes=1)
    digest.update(b"\n")
    return digest.hexdigest()


def capture(problem, original_map, *, binding, required_fields, budget, limits):
    """Return traces in ORIGINAL mesh/element/node/local-storage ordering.

    binding.map_sha256 is an externally anchored R1 artifact digest. It is checked
    against the exact frozen publication encoding of the supplied bounded tree
    (sorted indent-2 JSON, default ensure_ascii, UTF-8, final newline). The compact
    digest is returned separately as map_canonical_sha256. Other hashes remain
    caller assertions. Binding depth is <=62 because output embeds it one level
    deeper; the ordinary JSON tree bound remains 63.
    No equation numbers are read or used. Original value_index is trace metadata;
    live indices may differ, but the physical node/field/master graph must match.
    `additional_C1_excluded_since_construction` must be True; no readable native
    C1-reduction predicate is proved by the allowed source. A false/absent claim
    refuses. This is a conditional precondition, never a newly proved exclusion.
    Interrupts propagate; the caller's Budget retains attempts/completions/failures.
    """
    require(type(budget) is Budget and not budget.started, "fresh Budget required")
    require(type(limits) is dict and set(limits) == set(LIMITS), "limits keyset")
    for k in LIMITS:
        integer(limits[k], "limits exact nonnegative integers")
    require(limits["depth"] <= 63, "master depth ceiling <=63")
    budget.started = True
    _tree(binding, budget, limits, max_depth=62)
    _tree(required_fields, budget, limits)
    canonical_hash = _tree(original_map, budget, limits)
    map_hash = _r1_digest(original_map, budget)
    require(type(binding) is dict, "binding schema")
    for k in ("map_sha256", "state_sha256", "control_sha256", "preservation_sha256"):
        value = binding.get(k)
        require(type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value), "binding hash: " + k)
    require(binding["map_sha256"] == map_hash, "map binding mismatch")
    require(binding.get("dependency_commit") == "a186e07e1a7ea6b74ecc4f3a3fc39cc763d41618", "dependency binding")
    require(binding.get("model_commit") == "060a6e1af5889a979de9fba82fe82f7ffb9e12ad", "model binding")
    require(binding.get("frame") == "front-tip-relative-ALE", "frame binding")
    require(binding.get("additional_C1_excluded_since_construction") is True, "C1 reductions not excluded since construction")
    require(binding.get("qualified_state") is True, "caller-qualified state required")
    require(type(required_fields) is dict and set(required_fields) == {"liquid", "gas"}, "explicit required phases")
    for phase in required_fields:
        require(type(required_fields[phase]) is list and required_fields[phase] == list(FIELDS), "all three ordered velocity components required")
    require(type(original_map) is dict and original_map.get("schema") == SCHEMA and type(original_map.get("mode")) is int and original_map["mode"] == 1, "original R1 map schema/mode")
    require(original_map.get("additional_C1_constraints") == "refused by a guarded setter from before fresh Problem construction", "original C1 exclusion")
    require(original_map.get("periodic_nodes") == "refused" and original_map.get("coordinate_names") == ["r", "z"], "original periodic/coordinate schema")
    meshes, nodes = original_map.get("meshes"), original_map.get("nodes")
    require(type(meshes) is list and 2 <= len(meshes) <= limits["paths"], "map mesh shape")
    require(type(nodes) is list and 1 <= len(nodes) <= limits["nodes"], "map node shape")
    held, live_nodes, reverse, expected, observed = [], {}, {}, {}, {}

    def get(obj, name, *args, items=1, strings=0):
        budget.debit(getters=1, return_items=items, bytes=64*items+limits["string_bytes"]*strings)
        budget.attempted += 1
        try:
            result = getattr(obj, name)(*args)
        except BaseException:
            budget.failed += 1
            raise
        budget.completed += 1
        return result

    def seq(value, length, message):
        require(type(value) in (list, tuple) and len(value) == length, message)
        return value

    def nonperiodic(mesh, message):
        # The native periodic predicate itself scans nnode(), including a phase
        # root's bulk nodes. Reserve that traversal before entering the getter.
        count = integer(get(mesh, "nnode"), "mesh node scan ceiling", limits["mesh_nodes"])
        budget.debit(metadata=count)
        require(get(mesh, "has_periodic_nodes") is False, message)

    def key(value):
        seq(value, 3, "structural key shape")
        # Root/path addresses are nonnegative; a plain native face token is signed.
        require(all(type(v) is int for v in value) and value[0] >= 0
                and value[1] >= 0, "unassigned structural key")
        return tuple(value)

    for i, node in enumerate(nodes):
        budget.debit(metadata=1)
        require(type(node) is dict and type(node.get("id")) is int and node["id"] == i, "map node IDs/order")
        xy = seq(node.get("coordinates"), 2, "map coordinate shape")
        for v in xy:
            real(v, "map finite coordinate")
        incidences = node.get("incidences")
        require(type(incidences) is list and incidences, "master missing original incidence")
        for inc in incidences:
            budget.debit(metadata=1)
            require(type(inc) is dict and type(inc.get("path")) is str, "map incidence schema")
            loc = integer(inc.get("local_node"), "map incidence local", 2)
            ident = (inc["path"], key(inc.get("element")), loc)
            require(ident not in expected, "duplicate/ambiguous original incidence")
            expected[ident] = i

    original_entries = {}
    total_elements = 0
    for mesh in meshes:
        budget.debit(metadata=1)
        require(type(mesh) is dict, "map mesh schema")
        path = mesh.get("path")
        require(type(path) is str and any(path == p+"/interface" or path.startswith(p+"/interface/") for p in required_fields), "unsupported phase/path")
        require(all(part and part not in (".", "..") for part in path.split("/")), "malformed registry path")
        require(path not in original_entries, "duplicate mesh path")
        elements = mesh.get("elements")
        require(type(elements) is list, "map element shape")
        total_elements += len(elements)
        require(total_elements <= limits["elements"], "element ceiling")
        fields = mesh.get("fields")
        require(type(fields) is dict and len(fields) <= limits["fields"], "map field shape")
        for f in FIELDS:
            require(type(fields.get(f)) is str and fields[f].rsplit("/", 1)[-1] == "C2", "original required C2 field absent/space")
        bykey = {}
        for el in elements:
            budget.debit(metadata=1)
            require(type(el) is dict, "map element schema")
            ek = key(el.get("structural_key"))
            require(ek not in bykey, "duplicate original structural key")
            ids = el.get("connectivity_native_order")
            require(type(ids) is list and len(ids) in (1, 3), "map connectivity shape")
            count = len(ids)
            require(el.get("geometry_kind") == ("P2_line" if count == 3 else "point"), "map geometry kind")
            require(path.count("/") > 1 or count == 3, "root requires P2 line")
            for nid in ids:
                integer(nid, "map connectivity ID", len(nodes)-1)
            require(len(set(ids)) == count, "ambiguous repeated local node")
            localcoords = seq(el.get("local_coordinates"), count, "map local coordinate shape")
            if count == 3:
                vals = [real(seq(x, 1, "P2 reference shape")[0], "P2 reference finite") for x in localcoords]
                require(sorted(vals) in ([-1., 0., 1.], [0., .5, 1.]), "P2 reference nodes")
            else:
                seq(localcoords[0], 0, "point reference shape")
            for local, nid in enumerate(ids):
                integer(nid, "map connectivity ID", len(nodes)-1)
                ident = (path, ek, local)
                require(expected.get(ident) == nid, "map incidence/connectivity mismatch")
                observed[ident] = nid
            require(type(el.get("fields")) is dict, "map elemental fields")
            for f in FIELDS:
                slots = seq(el["fields"].get(f), count, "original field incidence shape")
                for local, slot in enumerate(slots):
                    require(type(slot) is dict and slot.get("local_storage") == local and slot.get("node") == ids[local], "original field order/node mismatch")
                    integer(slot.get("value_index"), "original physical value index", limits["nvalue"]-1)
            bykey[ek] = el
        original_entries[path] = (mesh, bykey)
    require(set(observed) == set(expected), "unresolved original node incidence")
    require(all(p+"/interface" in original_entries for p in required_fields), "both original phase roots required")

    live_entries = {}
    def walk(path, mesh, stack):
        budget.debit(metadata=1)
        require(path in original_entries, "extra current interface path")
        require(path not in live_entries and id(mesh) not in stack, "cyclic/duplicate current registry")
        require(len(live_entries) < limits["paths"], "current path ceiling")
        held.append(mesh)
        oldmesh, oldels = original_entries[path]
        nonperiodic(mesh, "periodic current mesh")
        count = integer(get(mesh, "nelement"), "current element count", limits["elements"])
        require(count == len(oldels), "current structural element count")
        rawkeys = get(mesh, "get_interface_element_structural_keys", items=3*count)
        # ndarray implements len/index and integer scalars' __index__; no numpy import.
        try:
            key_count = len(rawkeys)
            key_shape = tuple(rawkeys.shape) if hasattr(rawkeys, "shape") else (key_count,)
        except (TypeError, ValueError, AttributeError, OverflowError) as exc:
            raise Refusal("current structural key array shape") from exc
        require(key_count == 3*count, "current structural key array shape")
        require(key_shape == (3*count,), "current structural key rank")
        keys = []
        for j in range(count):
            budget.debit(metadata=1)
            try:
                ek = tuple(operator.index(rawkeys[3*j+k]) for k in range(3))
            except (TypeError, ValueError, IndexError, OverflowError) as exc:
                raise Refusal("current structural key integer") from exc
            require(all(type(v) is int for v in ek) and ek[0] >= 0
                    and ek[1] >= 0, "unassigned current structural key")
            keys.append(ek)
        require(len(set(keys)) == count and set(keys) == set(oldels), "current structural key mismatch")
        fields = get(mesh, "get_field_information", items=2*limits["fields"], strings=2*limits["fields"])
        require(type(fields) is dict and len(fields) <= limits["fields"], "current field schema/ceiling")
        for f in FIELDS:
            require(type(fields.get(f)) is str and fields[f] == oldmesh["fields"][f] and fields[f].rsplit("/", 1)[-1] == "C2", "current required C2 field absent/space")
        entries = {}
        for j, ek in enumerate(keys):
            el = get(mesh, "element_pt", j)
            held.append(el)
            old = oldels[ek]
            ids = old["connectivity_native_order"]
            require(integer(get(el, "nnode"), "current local node count", 3) == len(ids), "current local node count")
            natives = []
            for local, nid in enumerate(ids):
                budget.debit(metadata=1)
                node = get(el, "node_pt", local)
                require(node is not None, "missing current node")
                held.append(node)
                require(nid not in live_nodes or live_nodes[nid] is node, "actual alias split")
                require(id(node) not in reverse or reverse[id(node)] == nid, "actual alias merge")
                live_nodes[nid], reverse[id(node)] = node, nid
                natives.append(node)
                rc = get(el, "local_coordinate_of_node", local, items=len(old["local_coordinates"][local]))
                try:
                    rc_count = len(rc)
                    rc_shape = tuple(rc.shape) if hasattr(rc, "shape") else (rc_count,)
                    expected_count = len(old["local_coordinates"][local])
                    coordinates = list(rc) if rc_count == expected_count and rc_shape == (expected_count,) else None
                except (TypeError, ValueError, IndexError, OverflowError) as exc:
                    raise Refusal("current reference coordinate shape") from exc
                require(coordinates is not None, "current reference coordinate shape")
                require(coordinates == old["local_coordinates"][local], "same-incidence reference coordinate changed")
                require(get(node, "ndim") == 2, "current coordinate dimension")
                xy = [real(get(node, "x", k), "current finite coordinate") for k in (0, 1)]
                require(xy == nodes[nid]["coordinates"], "same-identity coordinates changed")
                require(get(node, "is_a_copy") is False, "periodic node copy")
            entries[ek] = (el, natives)
        live_entries[path] = entries
        budget.debit(metadata=1)
        children = getattr(mesh, "_interfacemeshes", None)
        require(type(children) is dict and len(children) <= limits["paths"], "current registry shape")
        for name, child in children.items():
            budget.debit(metadata=1)
            require(type(name) is str and len(name) <= limits["string_bytes"] and name and "/" not in name and name not in (".", ".."), "current registry name")
            walk(path+"/"+name, child, stack | {id(mesh)})
    for phase in ("liquid", "gas"):
        root = get(problem, "get_mesh", phase)
        held.append(root)
        nonperiodic(root, "periodic phase root")
        budget.debit(metadata=1)
        registry = getattr(root, "_interfacemeshes", None)
        require(type(registry) is dict and "interface" in registry, "missing current phase interface")
        walk(phase+"/interface", registry["interface"], set())
    require(set(live_entries) == set(original_entries), "missing current interface path")
    require(len(live_nodes) == len(nodes), "master missing current incidence")

    def emit(obj):
        _tree(obj, budget, limits, output=True)
        return obj

    def slot(node, old, el, field, stack):
        budget.debit(metadata=1)
        require(type(old) is dict, "original slot schema")
        integer(old.get("value_index"), "original physical value index", limits["nvalue"]-1)
        nid = reverse.get(id(node))
        require(nid is not None and live_nodes[nid] is node, "master missing structural incidence")
        index = integer(get(el, "get_nodal_index_by_name", node, field), "missing current master/field index", limits["nvalue"]-1)
        identity = (nid, field)
        require(identity not in stack, "cyclic hanging master chain")
        require(len(stack) <= limits["depth"], "master depth exceeded")
        nv = integer(get(node, "nvalue"), "current nvalue ceiling", limits["nvalue"])
        require(index < nv, "current field index outside storage")
        pinned = get(node, "is_pinned", index)
        hanging = get(node, "is_hanging", index)
        require(type(pinned) is bool and type(hanging) is bool, "native pin/hang boolean")
        oldmasters = old.get("masters")
        require(type(old.get("pinned")) is bool and type(old.get("hanging")) is bool and type(oldmasters) is list, "original pin/hang/master schema")
        require(hanging == old["hanging"], "original/current physical-slot hanging mismatch")
        masters = get(node, "get_hanging_masters", index, items=2*limits["masters"])
        require(type(masters) in (list, tuple) and len(masters) <= limits["masters"], "master return shape/ceiling")
        # Perturbation pins are NOT base pins, and are retained separately.
        require((hanging and masters and not pinned) or (not hanging and not masters), "inconsistent native hanging metadata")
        require(len(oldmasters) == len(masters), "original/current master count mismatch")
        raw = real(get(node, "value", index), "nonfinite raw base value")
        edges, total, terms = [], 0., []
        for pair, oldedge in zip(masters, oldmasters):
            budget.debit(metadata=1)
            seq(pair, 2, "native master pair shape")
            master, weight = pair
            held.append(master)
            weight = real(weight, "nonfinite real master weight")
            require(type(oldedge) is dict and type(oldedge.get("node")) is int and reverse.get(id(master)) == oldedge["node"], "original/current master identity mismatch or missing master")
            require(weight == real(oldedge.get("weight"), "original master weight finite"), "original/current master weight mismatch")
            sub = slot(master, oldedge.get("slot"), el, field, stack | {identity})
            total += weight
            terms.append(weight*sub["expanded"])
            edges.append(emit({"node": oldedge["node"], "weight": weight, "slot": sub}))
        if hanging:
            require(math.isfinite(total) and math.isclose(total, 1., rel_tol=0., abs_tol=1e-12), "native master weights not partition of unity")
            try:
                expanded = math.fsum(terms)
            except (OverflowError, ValueError) as exc:
                raise Refusal("nonfinite expanded base value") from exc
        else:
            expanded = raw
        require(math.isfinite(expanded), "nonfinite expanded base value")
        return emit({"node": nid, "field": field, "value_index": index,
                     "original_value_index": old["value_index"],
                     "pinned": pinned, "original_perturbation_pinned": old["pinned"],
                     "hanging": hanging, "raw": raw, "expanded": expanded,
                     "masters": edges})

    traces = []
    for mesh in meshes:
        path = mesh["path"]
        for old in mesh["elements"]:
            ek = tuple(old["structural_key"])
            el, natives = live_entries[path][ek]
            values = {}
            for field in FIELDS:
                budget.debit(metadata=1)
                pairs = get(el, "get_field_data_list", field, True, items=2*len(natives))
                seq(pairs, len(natives), "current field incidence shape")
                records = []
                for local, (node, oldslot) in enumerate(zip(natives, old["fields"][field])):
                    pair = seq(pairs[local], 2, "field data pair shape")
                    require(pair[0] is not None and pair[1] != -1, "required field absent at elemental slot")
                    require(pair[0] is node, "current field order/node mismatch")
                    index = integer(pair[1], "current field data index", limits["nvalue"]-1)
                    actual = get(el, "get_nodal_index_by_name", node, field)
                    require(type(actual) is int and actual == index, "native field incidence getters disagree")
                    record = slot(node, oldslot, el, field, set())
                    require(record["value_index"] == index, "native field index changed during capture")
                    records.append(record)
                values[field] = records
            traces.append(emit({"phase": path.split("/")[0], "path": path,
                                "structural_key": old["structural_key"],
                                "node_ids": old["connectivity_native_order"],
                                "local_coordinates": old["local_coordinates"],
                                "geometry_kind": old["geometry_kind"], "velocity": values}))
    return emit({"schema": "interface-base-velocity-conditional-v1", "applicability": APPLICABILITY,
                 "binding": binding, "map_sha256": map_hash,
                 "map_canonical_sha256": canonical_hash,
                 "frame": "front-tip-relative-ALE", "components": list(FIELDS),
                 "coordinate_names": ["r", "z"], "traces": traces})
