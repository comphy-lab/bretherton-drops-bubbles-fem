"""Explicit software-only native conformance; requires a separately admitted run.

Missing addon or unsupported routes fail or remain explicitly untested. The
harness makes no explicit operator calls; initialisation internals are unmeasured.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys

from verify_build import (ABI, COMMIT, CORE_SHA, absolute, add_input_arguments,
                          addon_identity, check_attestation, check_interpreter,
                          fresh_path, native_identity, require, reserve_output,
                          sha, verify_inputs, verify_linked, write_result)


def bits(value):
    return struct.unpack("=Q", struct.pack("=d", float(value)))[0]


def rejected(action):
    try:
        action()
    except (TypeError, ValueError, OverflowError, IndexError):
        return
    raise AssertionError("invalid request was accepted")


def run(addon, output_directory, info):
    # Native imports belong only to this explicitly invoked conformance phase.
    os.environ["PYOOMPH_JIT_CACHE"] = "0"
    native_identity(info)
    module = verify_linked(addon, info)
    from pyoomph import Equations, Problem
    from pyoomph.expressions import var_and_test, weak
    from pyoomph.meshes.mesh import MeshTemplate
    from pyoomph.generic.jit_cache import is_enabled
    require(not is_enabled(), "JIT cache must remain disabled")
    require(module.source_commit == COMMIT and module.core_sha256 == CORE_SHA, "addon pin mismatch")
    require(module.nanobind_abi_tag == ABI and module.copied_data_supported is False, "unsupported addon ABI")

    class Triangle(MeshTemplate):
        def define_geometry(self):
            domain = self.new_domain("domain")
            nodes = [self.add_node_unique(*xy) for xy in
                     ((0., 0.), (1., 0.), (0., 1.), (.5, 0.), (.5, .5), (0., .5))]
            domain.add_tri_2d_C2(*nodes)

    class Fields(Equations):
        def define_fields(self):
            self.define_scalar_field("q", "C2")
            self.define_scalar_field("pressure", "C1")

        def define_residuals(self):
            q, qt = var_and_test("q")
            p, pt = var_and_test("pressure")
            self.add_residual(weak(q, qt) + weak(p, pt))

    class Fixture(Problem):
        def define_problem(self):
            self += Triangle()
            self += Fields() @ "domain"

    with Fixture() as problem:
        problem.ignore_command_line = True
        problem.set_output_directory(str(output_directory))
        problem.set_c_compiler("system")
        problem.set_linear_solver("superlu")
        problem.initialise()
        mesh = problem.get_mesh("domain")
        require(mesh.nelement() == 1 and mesh.nnode() == 6, "fixture topology mismatch")
        element = mesh.element_pt(0)
        require(element.nnode() == 6 and element.dim() == 2 and element.get_meshio_type_index() == 9,
                "fixture element mismatch")
        nodes = [element.node_pt(i) for i in range(6)]
        require(all(not n.is_a_copy() and not n.is_hanging(-1) for n in nodes), "fixture nodes unsupported")
        qindex = element.get_nodal_index_by_name(nodes[0], "q")
        for n in nodes:
            n.set_value(qindex, 0.)
        nodes[0].set_value(qindex, -0.)
        data = nodes + [n.variable_position_pt() for n in nodes]
        require(all(0 < d.nvalue() <= 4 and 0 < d.ntstorage() <= 16 for d in data), "fixture storage outside bounds")
        slots = [(d, h, c) for d in data for h in range(d.ntstorage()) for c in range(d.nvalue())]

        def snapshot():
            dofs, mask = problem.get_current_dofs()
            return ([bits(d.value_at_t(h, c)) for d, h, c in slots],
                    [bits(v) for v in dofs], list(map(bool, mask)),
                    [bits(v) for v in problem.get_current_pinned_values(True)])

        before = snapshot()
        observed = module.partition(slots)
        require(len(observed) == len(slots), "partition length mismatch")
        require([v for _, v in observed] == before[0], "raw scalar bits mismatch")
        # Closed construction: distinct nodal/position components have separate storage.
        require(len({label for label, _ in observed}) == len(slots), "distinct fixture storage was merged")
        repeated = module.partition([(nodes[0], 0, qindex), (nodes[0], 0, qindex),
                                     (nodes[1], 0, qindex), (nodes[2], 0, qindex)])
        require(repeated[0] == repeated[1], "same-wrapper repeat changed label or bits")
        require(repeated[2][0] != repeated[3][0] and repeated[2][1] == repeated[3][1],
                "distinct equal-valued fixture scalars were merged")
        require(repeated[0][1] == bits(-0.) and repeated[2][1] == bits(0.), "signed-zero bits mismatch")
        dense = element.get_field_data_list("pressure", True)
        require(dense[0][0] is nodes[0], "field-route wrapper identity mismatch")
        # This is the same wrapper reached by two APIs, not a copied-Data alias test.
        field_repeat = module.partition([(nodes[0], 0, dense[0][1]), (dense[0][0], 0, dense[0][1])])
        require(field_repeat[0] == field_repeat[1], "field-route repeated wrapper mismatch")
        require(module.constraints_present(nodes) == [False] * 6, "unexpected fixture constraint presence")
        require(module.external_counts([element]) == [0], "unexpected fixture raw external count")
        bad = [True, -1, 2**32, nodes[0].ntstorage()]
        for value in bad:
            rejected(lambda value=value: module.partition([(nodes[0], value, qindex)]))
        for value in (True, -1, 2**32, nodes[0].nvalue()):
            rejected(lambda value=value: module.partition([(nodes[0], 0, value)]))
        for request in (None, [nodes[0], 0, qindex], (nodes[0], 0), (None, 0, 0)):
            rejected(lambda request=request: module.partition([request]))
        rejected(lambda: module.partition([(nodes[0], 0, qindex)] * (module.max_items + 1)))
        rejected(lambda: module.constraints_present([None]))
        rejected(lambda: module.external_counts([None]))
        rejected(lambda: module.partition([(element, 0, 0)]))
        rejected(lambda: module.constraints_present([data[-1]]))
        rejected(lambda: module.external_counts([nodes[0]]))
        require(snapshot() == before, "observations changed captured native state")
        require(os.environ.get("PYOOMPH_JIT_CACHE") == "0" and not is_enabled(), "JIT cache mode changed")
        jit = {}
        root = output_directory.resolve()
        for line in Path("/proc/self/maps").read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and ".so" in fields[5] and Path(fields[5]).is_relative_to(root):
                path = Path(fields[5]).resolve(strict=True)
                require(path.is_relative_to(root), "JIT library escaped fresh output")
                jit[str(path)] = sha(path)
        require(jit, "no fresh output JIT library was observed")
        return {"category": "SOFTWARE_API_TEST_ONLY", "status": "CONFORMANCE_PASSED",
                "jit_cache_mode": "DISABLED_PYOOMPH_JIT_CACHE_0", "loaded_fresh_jit_sha256": jit,
                "ignore_command_line": problem.ignore_command_line,
                "captured_scalar_count": len(slots), "history_extents": [d.ntstorage() for d in data],
                "unchanged_captured_values_positions_histories_free_dofs_pins": True,
                "labels_raw_bits_bounds_constraints_raw_external_zero_checked": True,
                "copied_periodic_alias_route_tested": False, "ode_external_route_tested": False,
                "nonempty_constraint_route_tested": False, "nonzero_external_count_route_tested": False,
                "repeated_wrapper_test_only": True,
                "production_ownership_certificate": False, "scientific_simulation_evidence": False,
                "harness_declared_explicit_operator_calls": {"residual": 0, "jacobian": 0,
                                                              "solve": 0, "restoration": 0},
                "initialisation_internal_operator_calls": "UNMEASURED"}


def main():
    require(not sys.flags.optimize, "optimised Python is unsupported")
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_arguments(parser)
    parser.add_argument("--addon", type=Path, required=True)
    parser.add_argument("--compile-commands", type=Path, required=True)
    parser.add_argument("--build-attestation", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--output-receipt", type=Path, required=True)
    parser.add_argument("--admit-native-conformance", action="store_true")
    args = parser.parse_args()
    if not args.admit_native_conformance:
        parser.error("native conformance requires explicit separate admission")
    output = fresh_path(args.output_receipt)
    directory = fresh_path(args.output_directory)
    info = verify_inputs(args)
    check_interpreter(info)
    addon, commands = absolute(args.addon), absolute(args.compile_commands)
    identity = addon_identity(addon, commands, info)
    attestation = absolute(args.build_attestation)
    check_attestation(attestation, identity)
    stamp_sha = sha(attestation)
    with reserve_output(output) as stream:
        try:
            directory.mkdir()
            result = run(addon, directory, info)
            require(verify_inputs(args) == info and addon_identity(addon, commands, info) == identity
                    and sha(attestation) == stamp_sha, "inputs changed during conformance")
        except BaseException as error:
            write_result(stream, {"category": "SOFTWARE_API_TEST_ONLY", "status": "FAILED",
                                  "identity": identity, "build_attestation_sha256": stamp_sha,
                                  "error_type": type(error).__name__, "error": str(error)})
            raise
        write_result(stream, {**result, "identity": identity, "build_attestation": str(attestation),
                              "build_attestation_sha256": stamp_sha})


if __name__ == "__main__":
    main()
