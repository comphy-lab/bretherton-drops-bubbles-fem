"""Explicit software-only guard suite; see README for invocation.

Missing metadata arguments fail instead of producing passing skips.
"""
import argparse
import ast
import importlib.abc
import importlib.machinery
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout

import conformance
import verify_build as guard

INPUTS = None
NATIVE = {"pyoomph", "_pyoomph_core", "_pressure_storage_identity"}


def native_name(name):
    return name.split(".")[0] in NATIVE


class NativeBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if native_name(fullname):
            raise AssertionError("native import blocked")


class Guards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if INPUTS is None:
            raise RuntimeError("use the documented explicit metadata arguments")
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.blocker = NativeBlocker()
        if any(native_name(name) for name in sys.modules):
            raise RuntimeError("software-only suite requires no preloaded native modules")
        sys.meta_path.insert(0, cls.blocker)
        original_spec = importlib.util.spec_from_file_location
        original_create = importlib.machinery.ExtensionFileLoader.create_module
        original_execute = importlib.machinery.ExtensionFileLoader.exec_module

        def blocked_spec(name, *args, **kwargs):
            if native_name(name):
                raise AssertionError("native file-spec blocked")
            return original_spec(name, *args, **kwargs)

        def blocked_create(loader, spec):
            if native_name(loader.name):
                raise AssertionError("native extension creation blocked")
            return original_create(loader, spec)

        def blocked_execute(loader, module):
            if native_name(loader.name):
                raise AssertionError("native extension execution blocked")
            return original_execute(loader, module)

        cls.patches = [patch.object(importlib.util, "spec_from_file_location", blocked_spec),
            patch.object(importlib.machinery.ExtensionFileLoader, "create_module", blocked_create),
            patch.object(importlib.machinery.ExtensionFileLoader, "exec_module", blocked_execute)]
        for item in cls.patches:
            item.start()
        receipt = Path(INPUTS.receipt)
        cls.build = json.loads(receipt.read_text())
        cache = cls.build["cmake_cache"]
        env = json.loads(Path(cls.build["environment_receipt"]).read_text())
        cls.args = argparse.Namespace(receipt=str(receipt), source=cache["CMAKE_HOME_DIRECTORY"],
            nanobind=INPUTS.nanobind, core=env["pyoomph"]["core_path"], wheel=INPUTS.wheel)
        cls.info = guard.verify_inputs(cls.args)

    @classmethod
    def tearDownClass(cls):
        for item in reversed(cls.patches):
            item.stop()
        sys.meta_path.remove(cls.blocker)
        cls.temp.cleanup()

    def test_original_inputs_and_pinned_wheel(self):
        self.assertEqual(guard.verify_inputs(self.args)["nanobind_wheel_sha256"], guard.WHEEL_SHA)

    def test_configuration_mismatches(self):
        for key in ("PYOOMPH_USE_MPI", "PYOOMPH_PARANOID", "PYOOMPH_HAS_SPECTRA",
                    "PYOOMPH_HAS_TQMESH", "PYOOMPH_ENABLE_JIT_CACHE", "CMAKE_BUILD_TYPE", "OpenMP_CXX_FLAGS"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "unsupported core configuration"):
                guard.verify_configuration(dict(self.build["cmake_cache"], **{key: "unsupported"}))

    def test_compiler_commit_and_dirty_source_mismatches(self):
        original = guard.command
        for kind in ("compiler", "commit", "dirty"):
            def changed(argv):
                if kind == "compiler" and "--version" in argv:
                    return "other compiler"
                if kind == "commit" and "rev-parse" in argv:
                    return "other commit"
                if kind == "dirty" and "status" in argv:
                    return " M src/nodes.hpp"
                return original(argv)
            with self.subTest(kind=kind), patch.object(guard, "command", changed), self.assertRaises(ValueError):
                guard.verify_inputs(self.args)

    def test_receipt_and_core_locations(self):
        args = argparse.Namespace(**vars(self.args))
        args.receipt = str(self.root / "changed.json")
        Path(args.receipt).write_text(json.dumps(self.build))
        with self.assertRaisesRegex(ValueError, "unsupported original build receipt"):
            guard.verify_inputs(args)
        args = argparse.Namespace(**vars(self.args))
        args.core = args.receipt
        with self.assertRaisesRegex(ValueError, "not the original installed core"):
            guard.verify_inputs(args)

    def test_wheel_and_extracted_bytes_are_both_bound(self):
        wheel = self.root / "bad.whl"
        wheel.write_bytes(b"not the pinned wheel")
        with self.assertRaisesRegex(ValueError, "wheel artifact"):
            guard.verify_nanobind(wheel, Path(self.args.nanobind))
        with patch.object(guard, "tree_manifest", return_value={"changed.h": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "tree differs from pinned wheel"):
                guard.verify_nanobind(Path(self.args.wheel), Path(self.args.nanobind))

    def test_original_flags_macros_and_include_order(self):
        with patch.object(guard, "NINJA_SHA", "0" * 64):
            with self.assertRaisesRegex(ValueError, "build.ninja changed"):
                guard.verify_inputs(self.args)
        original = guard.binding_edge
        for key in ("DEFINES", "FLAGS", "INCLUDES"):
            def changed(text):
                edge = original(text)
                edge[key].append("unapproved-input")
                return edge
            with self.subTest(key=key), patch.object(guard, "binding_edge", changed), self.assertRaises(ValueError):
                guard.verify_inputs(self.args)

    def test_addon_compile_command_rejects_layout_flags_and_overrides(self):
        source = Path(guard.__file__).with_name("module.cpp").resolve()
        definitions = ["NB_DOMAIN=pyoomph", "PYOOMPH_ENABLE_JIT_CACHE", "PYOOMPH_GINAC_HASH_PATCHED",
            "PYOOMPH_HAS_OPENMP", "PYOOMPH_HAS_SPECTRA", "PYOOMPH_HAS_TQMESH", "Py_LIMITED_API=0x030C0000",
            "_pressure_storage_identity_EXPORTS", 'PYOOMPH_VERIFIED_SOURCE_COMMIT="' + guard.COMMIT + '"',
            'PYOOMPH_VERIFIED_CORE_SHA256="' + guard.CORE_SHA + '"',
            'PYOOMPH_MODULE_SOURCE_SHA256="' + guard.sha(source) + '"',
            'PYOOMPH_CMAKE_SOURCE_SHA256="' + guard.sha(source.with_name("CMakeLists.txt")) + '"']
        flags = ["-O3", "-DNDEBUG", "-std=gnu++17", "-fPIC", "-fvisibility=hidden", "-fno-stack-protector",
                 "-Os", "-ffunction-sections", "-fdata-sections", "-fopenmp"]
        includes = [self.info["python_include"], self.args.nanobind + "/include", self.args.source + "/src",
                    self.args.source + "/src/thirdparty", self.args.source + "/src/thirdparty/oomph-lib/include"]
        base = [self.info["compiler"]] + ["-D" + x for x in definitions] + flags + ["-I" + x for x in includes]
        path = self.root / "commands.json"
        path.write_text(json.dumps([{"file": str(source), "arguments": base + ["-o", "test.o", "-c", str(source)]}]))
        guard.check_compile_commands(path, self.info)
        for bad in ("-DOOMPH_HAS_MPI", "-DPARANOID", "-include", "-I/other"):
            path.write_text(json.dumps([{"file": str(source), "arguments": base + [bad]}]))
            with self.subTest(flag=bad), self.assertRaises(ValueError):
                guard.check_compile_commands(path, self.info)
        wrong_order = list(base)
        a, b = wrong_order.index("-O3"), wrong_order.index("-Os")
        wrong_order[a], wrong_order[b] = wrong_order[b], wrong_order[a]
        system_include = list(base)
        system_include[system_include.index("-I" + includes[0])] = "-isystem"
        system_include.insert(system_include.index("-isystem") + 1, includes[0])
        for bad in (wrong_order, base + ["-fPIC"], system_include):
            path.write_text(json.dumps([{"file": str(source), "arguments": bad}]))
            with self.assertRaises(ValueError):
                guard.check_compile_commands(path, self.info)

    def test_failed_or_stale_attestation_is_rejected(self):
        path = self.root / "attestation.json"
        identity = {"addon_sha256": "current", "input_manifest_sha256": "exact-inputs"}
        good = {"schema": "storage-identity-build-attestation-v1", "status": "VERIFIED", "identity": identity}
        path.write_text(json.dumps(good))
        guard.check_attestation(path, identity)
        for bad in ({**good, "status": "FAILED"}, {**good, "identity": {**identity, "addon_sha256": "old"}}):
            path.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "attestation"):
                guard.check_attestation(path, identity)

    def test_output_paths_are_fresh_and_reserved_exclusively(self):
        with self.assertRaisesRegex(ValueError, "absolute"):
            guard.fresh_path("relative-result.json")
        path = guard.fresh_path(self.root / "reserved.json")
        with guard.reserve_output(path) as stream:
            guard.write_result(stream, {"status": "SOFTWARE_FIXTURE"})
        with self.assertRaisesRegex(ValueError, "already exists"):
            guard.fresh_path(path)
        link = self.root / "dangling"
        link.symlink_to(self.root / "absent")
        with self.assertRaisesRegex(ValueError, "already exists"):
            guard.fresh_path(link)

    def test_optimised_conformance_refuses_before_inputs_or_native_import(self):
        tree = ast.parse(Path(conformance.__file__).read_text())
        self.assertFalse(any(isinstance(node, ast.Assert) for node in ast.walk(tree)))
        args = ["conformance.py", "--admit-native-conformance"]
        for option in ("receipt", "source", "core", "nanobind", "wheel", "addon", "compile-commands",
                       "build-attestation", "output-directory", "output-receipt"):
            args.extend(["--" + option, "/unused"])
        with patch.object(sys, "argv", args), patch.object(sys, "flags", argparse.Namespace(optimize=1)):
            with self.assertRaisesRegex(ValueError, "optimised"):
                conformance.main()

    def test_native_import_and_file_spec_paths_are_blocked(self):
        with self.assertRaisesRegex(AssertionError, "native import blocked"):
            __import__("pyoomph")
        with self.assertRaisesRegex(AssertionError, "file-spec"):
            importlib.util.spec_from_file_location("_pressure_storage_identity", "/unused.so")
        loader = importlib.machinery.ExtensionFileLoader("_pressure_storage_identity", "/unused.so")
        with self.assertRaisesRegex(AssertionError, "extension creation"):
            loader.create_module(None)
        with self.assertRaisesRegex(AssertionError, "extension execution"):
            loader.exec_module(None)

    def test_unresolved_symbol_and_duplicate_core_rejected(self):
        core = Path(self.args.core)
        with patch.object(Path, "read_text", return_value=f"0 0 0 0 0 {core}\n0 0 0 0 0 /other/_pyoomph_core.abi3.so\n"):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                guard.mapped_core(core)
        needed = f"(NEEDED) [{core}]\n(NEEDED) [libstdc++.so.6]\n(NEEDED) [libgcc_s.so.1]"
        with patch.object(guard, "command", return_value=needed), \
             patch.object(guard, "symbols", side_effect=lambda path, defined: set() if defined else {"unknown_native"}), \
             patch.object(Path, "read_text", return_value=""):
            with self.assertRaisesRegex(ValueError, "unknown_native"):
                guard.verify_linked(self.root / "unbuilt.so", {"core": str(core)})

    def test_versioned_runtime_name_requires_exact_soname(self):
        versioned = self.root / "libstdc++.so.6.0.35"
        maps = f"0 0 0 0 0 {versioned}\n0 0 0 0 0 {versioned}\n"
        with patch.object(Path, "read_text", return_value=maps), \
             patch.object(guard, "command", return_value="(SONAME) [libstdc++.so.6]") as readelf:
            self.assertEqual(guard.mapped_runtime_libraries(), {versioned})
            self.assertEqual(readelf.call_count, 1)
        with patch.object(Path, "read_text", return_value=maps), \
             patch.object(guard, "command", return_value="(SONAME) [libunexpected.so]"):
            with self.assertRaisesRegex(ValueError, "SONAME mismatch"):
                guard.mapped_runtime_libraries()

    def test_header_content_and_native_dependency_rejections(self):
        original = guard.sha
        def changed(path):
            return "0" * 64 if str(path).endswith("/src/nodes.hpp") else original(path)
        with patch.object(guard, "sha", changed):
            with self.assertRaisesRegex(ValueError, "header content changed"):
                guard.verify_headers(Path(self.args.source))
        core = self.args.core
        for needed in ("(NEEDED) [libstdc++.so.6]", f"(NEEDED) [{core}]\n(NEEDED) [libunexpected.so]"):
            with patch.object(guard, "command", return_value=needed):
                with self.assertRaisesRegex(ValueError, "DT_NEEDED"):
                    guard.verify_linked(self.root / "unbuilt.so", {"core": core})

    def test_stale_build_refuses_attestation_identity(self):
        addon = self.root / "synthetic-addon"
        addon.write_bytes(b"software fixture, not native code")
        commands = self.root / "compile_commands.json"
        commands.write_text("[]")
        (self.root / "build.ninja").write_text("software graph fixture")
        with patch.object(guard, "check_compile_commands"), patch.object(guard, "command", return_value="[1/1] link\n"):
            with self.assertRaisesRegex(ValueError, "stale or dirty"):
                guard.addon_identity(addon, commands, self.info)

    def test_certification_stamp_success_and_failure_contract(self):
        addon = self.root / "synthetic-certify-addon"
        addon.write_bytes(b"software fixture, not native code")
        commands = self.root / "synthetic-commands.json"
        commands.write_text("[]")
        identity = {"software_fixture": True, "addon_sha256": guard.sha(addon)}
        for success in (True, False):
            output = self.root / ("success-stamp.json" if success else "failed-stamp.json")
            argv = ["verify_build.py", "--stage", "certify", "--admit-native-imports",
                    "--addon", str(addon), "--compile-commands", str(commands), "--output-attestation", str(output)]
            for key, value in vars(self.args).items():
                argv.extend(["--" + key, value])
            stdout = io.StringIO()
            with patch.object(sys, "argv", argv), patch.object(guard, "verify_inputs", return_value=self.info), \
                 patch.object(guard, "check_interpreter"), patch.object(guard, "addon_identity", return_value=identity), \
                 patch.object(guard, "native_identity"), patch.object(guard, "verify_linked", 
                     side_effect=None if success else RuntimeError("synthetic native-check refusal")), redirect_stdout(stdout):
                if success:
                    guard.main()
                else:
                    with self.assertRaisesRegex(RuntimeError, "synthetic native-check refusal"):
                        guard.main()
            stamp = json.loads(output.read_text())
            self.assertEqual(stamp["status"], "VERIFIED" if success else "FAILED")
            self.assertEqual(stamp["identity"], identity)
            if success:
                self.assertTrue({"core", "source_commit", "core_sha256", "compiler", "python"} <= json.loads(stdout.getvalue()).keys())
            else:
                self.assertEqual(stamp["error_type"], "RuntimeError")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("receipt", "nanobind", "wheel"):
        parser.add_argument("--" + key, required=True)
    INPUTS = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Guards))
    raise SystemExit(0 if result.wasSuccessful() else 1)
