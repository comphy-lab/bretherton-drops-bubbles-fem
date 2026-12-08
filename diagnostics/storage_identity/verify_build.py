"""Strict provenance checks for one read-only, non-MPI a186 companion build.

The inputs stage imports no native module. Only explicit certification imports
native code; configure/relink never does. No receipt-supplied command is executed.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import importlib
import importlib.util
import json
import io
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import sysconfig
import zipfile

COMMIT = "a186e07e1a7ea6b74ecc4f3a3fc39cc763d41618"
CORE_SHA = "820b3a5d53007d436655c18ceec16634285ba806d8778bb6dc4b09703456e377"
BUILD_SHA = "e890e7f605980725764e67d762320f108a857e56eae61ac6112270ca10563065"
NINJA_SHA = "8187fe1022f2c685e3bbf7ff5ebb9ac166f713119737fa0d1b02e6381a785dc0"
WHEEL_SHA = "c37957ffd5eac7eda349cff3622ecd32e5ee1244ecc912c99b5bc8188bafd16e"
ABI = "v16_system_libstdcpp_gxx_abi_1xxx_use_cxx11_abi_1_stable"
HEADER_SHA = "a0e2375e78367a4ae17bafdcd35a4d74f41699a7c0d5638fbf2c12486a15dd83"
HEADER_PATHS = ("src/nodes.hpp", "src/oomph_lib.hpp") + tuple(
    "src/thirdparty/oomph-lib/include/" + name for name in """
    Qelement_face_coordinate_translation_schemes.h Qelements.h Vector.h algebraic_elements.h
    binary_tree.h communicator.h domain.h double_vector.h double_vector_with_halo.h
    element_with_moving_nodes.h elements.h error_estimator.h explicit_timesteppers.h
    generalised_timesteppers.h geom_objects.h integral.h linear_algebra_distribution.h
    macro_element.h map_matrix.h matrices.h mesh.h nodes.h octree.h oomph_definitions.h
    oomph_utilities.h orthpoly.h problem.h quadtree.h refineable_elements.h
    refineable_line_element.h refineable_mesh.h refineable_quad_element.h shape.h
    timesteppers.h tree.h tree.template.cc""".split())
SYSTEM_LIBS = {"libstdc++.so.6", "libm.so.6", "libgcc_s.so.1", "libc.so.6",
               "libgomp.so.1", "ld-linux-x86-64.so.2"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    return digest.hexdigest()


def command(argv):
    return subprocess.run(argv, check=True, capture_output=True, text=True,
                          timeout=60).stdout


def absolute(path):
    path = Path(path)
    require(path.is_absolute(), "an absolute existing path is required")
    return path.resolve(strict=True)


def tree_manifest(root):
    result = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "input-tree symlinks are unsupported")
        if path.is_file():
            result[path.relative_to(root).as_posix()] = sha(path)
    require(bool(result), "empty input tree")
    return result


def verify_nanobind(wheel, root):
    """Bind every consumed package byte to the pinned wheel and its RECORD."""
    require(wheel.stat().st_size == 243830 and sha(wheel) == WHEEL_SHA,
            "unsupported nanobind wheel artifact")
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)), "duplicate wheel members")
        record = "nanobind-2.9.2.dist-info/RECORD"
        rows = list(csv.reader(io.StringIO(archive.read(record).decode())))
        require({row[0] for row in rows} == set(names), "incomplete wheel RECORD")
        for name, digest, size in rows:
            if name == record:
                require(not digest and not size, "unexpected RECORD self-hash")
                continue
            raw = archive.read(name)
            expected = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(raw).digest()).decode().rstrip("=")
            require(digest == expected and int(size) == len(raw), "wheel RECORD mismatch")
        expected_tree = {name.removeprefix("nanobind/"): hashlib.sha256(archive.read(name)).hexdigest()
                         for name in names if name.startswith("nanobind/")}
        require(tree_manifest(root) == expected_tree, "nanobind tree differs from pinned wheel")
    encoded = json.dumps(expected_tree, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def binding_edge(ninja):
    match = re.search(r"build CMakeFiles/_pyoomph_core.dir/src/nanobind/mesh.cpp.o:.*?(?=\n\n)",
                      ninja, re.S)
    require(match is not None, "original binding compile edge unavailable")
    return {key: shlex.split(re.search(r"\n  " + key + r" = ([^\n]+)", match[0])[1])
            for key in ("DEFINES", "FLAGS", "INCLUDES")}


def verify_configuration(cache):
    for key, value in {"PYOOMPH_USE_MPI": "OFF", "PYOOMPH_PARANOID": "OFF",
                       "PYOOMPH_HAS_SPECTRA": "ON", "PYOOMPH_HAS_TQMESH": "ON",
                       "PYOOMPH_ENABLE_JIT_CACHE": "ON", "CMAKE_BUILD_TYPE": "Release",
                       "OpenMP_CXX_FLAGS": "-fopenmp"}.items():
        require(cache.get(key) == value, "unsupported core configuration: " + key)


def verify_headers(source):
    # This immutable a186 include closure is checked by content, not Git stat data.
    values = {path: sha(source / path) for path in HEADER_PATHS}
    digest = hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(digest == HEADER_SHA, "a186 consumed header content changed")


def verify_inputs(args):
    receipt = absolute(args.receipt)
    require(sha(receipt) == BUILD_SHA, "unsupported original build receipt")
    build = json.loads(receipt.read_text())
    require(build["commit"] == COMMIT and build["core_sha256"] == CORE_SHA,
            "original build pin mismatch")
    for row in build["evidence_files"].values():
        require(sha(absolute(row["path"])) == row["sha256"], "retained build evidence changed")
    cache = build["cmake_cache"]
    verify_configuration(cache)
    require(cache["CMAKE_CXX_COMPILER"] == "/usr/bin/g++", "unsupported compiler")
    compiler = command([cache["CMAKE_CXX_COMPILER"], "--version"])
    require(compiler == build["compiler_tools"]["cxx"]["output"], "compiler version changed")
    source = absolute(args.source)
    require(source == absolute(cache["CMAKE_HOME_DIRECTORY"]), "use the original source tree")
    require(command(["git", "--no-optional-locks", "-C", str(source), "rev-parse", "HEAD"]).strip() == COMMIT,
            "source commit mismatch")
    require(not command(["git", "--no-optional-locks", "-C", str(source), "status", "--porcelain",
                         "--untracked-files=all", "--ignored", "--", "src"]).strip(),
            "source headers are modified or contain untracked overrides")
    verify_headers(source)
    nanobind = absolute(args.nanobind)
    wheel = absolute(args.wheel)
    input_digest = verify_nanobind(wheel, nanobind)
    # The complete original edge is independently pinned, including flags/order.
    ninja_path = receipt.parent / "cmake" / "build.ninja"
    require(sha(ninja_path) == NINJA_SHA, "original build.ninja changed")
    edge = binding_edge(ninja_path.read_text())
    require(set(edge["DEFINES"]) == {"-DNB_DOMAIN=pyoomph", "-DPYOOMPH_ENABLE_JIT_CACHE",
            "-DPYOOMPH_GINAC_HASH_PATCHED", "-DPYOOMPH_HAS_OPENMP", "-DPYOOMPH_HAS_SPECTRA",
            "-DPYOOMPH_HAS_TQMESH", "-DPy_LIMITED_API=0x030C0000", "-D_pyoomph_core_EXPORTS"},
            "unsupported original binding macros")
    flags = ["-O3", "-DNDEBUG", "-std=gnu++17", "-fPIC", "-fvisibility=hidden",
             "-fno-stack-protector", "-Os", "-ffunction-sections", "-fdata-sections", "-fopenmp"]
    require(edge["FLAGS"] == flags, "unsupported original binding flags")
    original_includes = [cache["Python_INCLUDE_DIR"], cache["NB_DIR"] + "/include",
                         str(source / "src"), str(source / "src/thirdparty"),
                         cache["PYOOMPH_THIRDPARTY_PREFIX"] + "/include",
                         str(source / "src/thirdparty/oomph-lib/include")]
    require(edge["INCLUDES"] == ["-I" + path for path in original_includes],
            "unsupported original binding include order")
    env = json.loads(Path(build["environment_receipt"]).read_text())
    core = absolute(args.core)
    require(core == absolute(env["pyoomph"]["core_path"]), "core is not the original installed core")
    require(sha(core) == CORE_SHA, "native core changed")
    require(ABI.encode() in core.read_bytes(), "native nanobind ABI tag mismatch")
    return {"core": str(core), "source_commit": COMMIT, "core_sha256": CORE_SHA,
            "source": str(source), "build_receipt": str(receipt), "build_receipt_sha256": BUILD_SHA,
            "header_manifest_sha256": HEADER_SHA,
            "build_ninja_sha256": NINJA_SHA, "nanobind": str(nanobind),
            "nanobind_wheel": str(wheel), "nanobind_wheel_sha256": WHEEL_SHA,
            "nanobind_abi_tag": ABI, "input_manifest_sha256": input_digest,
            "python": env["interpreter"]["path"], "compiler": cache["CMAKE_CXX_COMPILER"],
            "python_include": cache["Python_INCLUDE_DIR"]}


def mapped_core(core):
    paths = {line.split(maxsplit=5)[-1].strip() for line in Path("/proc/self/maps").read_text().splitlines()
             if "_pyoomph_core" in line}
    require(paths == {str(core)}, "duplicate, relocated or deleted core mapping")


def native_identity(info):
    check_interpreter(info)
    os.environ["PYOOMPH_JIT_CACHE"] = "0"
    native = importlib.import_module("pyoomph._pyoomph_core")
    core = absolute(info["core"])
    require(Path(native.__file__).resolve() == core and sha(core) == CORE_SHA,
            "imported core identity mismatch")
    mapped_core(core)


def check_interpreter(info):
    require(not sys.flags.optimize, "optimised Python is unsupported")
    require(sys.version_info[:3] == (3, 13, 14) and not sysconfig.get_config_var("Py_GIL_DISABLED"),
            "unsupported interpreter ABI")
    require(Path(sys.executable).absolute() == Path(info["python"]).absolute(),
            "use the original environment interpreter")


def check_compile_commands(path, info):
    entries = json.loads(path.read_text())
    source = Path(__file__).with_name("module.cpp").resolve()
    matches = [entry for entry in entries if Path(entry["file"]).resolve() == source]
    require(len(matches) == 1, "exactly one addon compile command is required")
    tokens = matches[0].get("arguments") or shlex.split(matches[0]["command"])
    require(Path(tokens[0]).resolve() == Path(info["compiler"]).resolve(), "addon compiler mismatch")
    definitions, includes, flags = [], [], []
    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token in ("-o", "-c", "-MT", "-MF"):
            index += 2
            continue
        require(token != "-isystem" and not token.startswith("-isystem="), "system include overrides unsupported")
        if token == "-I":
            includes.append(tokens[index + 1])
            index += 2
            continue
        if token.startswith("-D"):
            definitions.append(token[2:])
        elif token.startswith("-I"):
            includes.append(token[2:])
        else:
            flags.append(token)
        index += 1
    require(set(definitions) == {"NDEBUG", "NB_DOMAIN=pyoomph", "PYOOMPH_ENABLE_JIT_CACHE",
            "PYOOMPH_GINAC_HASH_PATCHED", "PYOOMPH_HAS_OPENMP", "PYOOMPH_HAS_SPECTRA",
            "PYOOMPH_HAS_TQMESH", "Py_LIMITED_API=0x030C0000", "_pressure_storage_identity_EXPORTS",
            'PYOOMPH_VERIFIED_SOURCE_COMMIT="' + COMMIT + '"',
            'PYOOMPH_VERIFIED_CORE_SHA256="' + CORE_SHA + '"',
            'PYOOMPH_MODULE_SOURCE_SHA256="' + sha(source) + '"',
            'PYOOMPH_CMAKE_SOURCE_SHA256="' + sha(source.with_name("CMakeLists.txt")) + '"'}, "addon macro mismatch")
    expected = {"-O3", "-std=gnu++17", "-fPIC", "-fvisibility=hidden",
                "-fno-stack-protector", "-Os", "-ffunction-sections", "-fdata-sections", "-fopenmp"}
    require(set(flags) == expected and len(flags) == len(expected) and flags.index("-O3") < flags.index("-Os"),
            "addon flags differ from the original binding configuration")
    source_root, nanobind = Path(info["source"]), Path(info["nanobind"])
    require(includes == [info["python_include"], str(nanobind / "include"), str(source_root / "src"),
                         str(source_root / "src/thirdparty"), str(source_root / "src/thirdparty/oomph-lib/include")],
            "addon include order or namespace mismatch")


def addon_identity(addon, compile_commands, info):
    check_compile_commands(compile_commands, info)
    dry_run = command(["/usr/bin/ninja", "-C", str(compile_commands.parent), "-n"])
    lines = dry_run.strip().splitlines()
    require(1 <= len(lines) <= 2 and lines[-1] == "ninja: no work to do."
            and (len(lines) == 1 or lines[0].startswith("ninja: Entering directory ")),
            "addon build is stale or dirty")
    source = Path(__file__).resolve().parent
    return {**info, "addon": str(addon), "addon_sha256": sha(addon),
            "compile_commands": str(compile_commands), "compile_commands_sha256": sha(compile_commands),
            "build_graph_sha256": sha(compile_commands.parent / "build.ninja"), "ninja_dry_run": "NO_WORK",
            "verifier_sources": {name: sha(source / name) for name in
                                 ("CMakeLists.txt", "module.cpp", "verify_build.py", "conformance.py")},
            "interpreter": {"executable": str(Path(sys.executable).absolute()), "version": sys.version,
                            "optimise": sys.flags.optimize, "free_threaded": bool(sysconfig.get_config_var("Py_GIL_DISABLED"))}}


def check_attestation(path, identity):
    stamp = json.loads(path.read_text())
    require(stamp == {"schema": "storage-identity-build-attestation-v1", "status": "VERIFIED",
                      "identity": identity}, "missing, failed or mismatched build attestation")


def fresh_path(value):
    path = Path(value)
    require(path.is_absolute(), "an absolute fresh output path is required")
    path = path.parent.resolve(strict=True) / path.name
    require(not os.path.lexists(path), "output already exists")
    return path


def reserve_output(path):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    return os.fdopen(descriptor, "w")


def write_result(stream, value):
    json.dump(value, stream, indent=2, allow_nan=False)
    stream.write("\n")
    stream.flush()
    os.fsync(stream.fileno())


def symbols(path, defined):
    text = command(["nm", "-D", "--defined-only" if defined else "--undefined-only", str(path)])
    return {line.split()[-1].split("@")[0] for line in text.splitlines() if line.split()}


def mapped_runtime_libraries():
    libraries = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6:
            continue
        path = Path(fields[5].strip())
        soname = next((name for name in SYSTEM_LIBS
                       if path.name == name or path.name.startswith(name + ".")), None)
        if soname and path not in libraries:
            observed = re.findall(r"\(SONAME\).*?\[([^]]+)\]", command(["readelf", "-d", str(path)]))
            require(observed == [soname], "mapped runtime SONAME mismatch")
            libraries.add(path)
    return libraries


def verify_linked(addon, info):
    core = absolute(info["core"])
    dynamic = command(["readelf", "-d", str(addon)])
    needed = set(re.findall(r"\(NEEDED\).*?\[([^]]+)\]", dynamic))
    require({str(core), "libstdc++.so.6", "libgcc_s.so.1"} <= needed and needed <= SYSTEM_LIBS | {str(core)},
            "unexpected or missing exact-core DT_NEEDED")
    defined = symbols(addon, True)
    require(not any(name.startswith(("_ZNSt", "_ZSt", "__cxa_", "_Unwind_")) for name in defined),
            "addon contains a private C++ runtime")
    libraries = {core} | mapped_runtime_libraries()
    available = set().union(*(symbols(path, True) for path in libraries))
    optional = {"__gmon_start__", "_ITM_deregisterTMCloneTable", "_ITM_registerTMCloneTable"}
    unresolved = {s for s in symbols(addon, False) - available - optional
                  if not s.startswith(("Py", "_Py"))}
    require(not unresolved, "unresolved non-Python native symbols: " + repr(sorted(unresolved)))
    spec = importlib.util.spec_from_file_location("_pressure_storage_identity", addon)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(module.source_commit == COMMIT and module.core_sha256 == CORE_SHA,
            "addon provenance attributes mismatch")
    require(module.nanobind_abi_tag == ABI, "addon nanobind ABI mismatch")
    source = Path(__file__).resolve().parent
    require(module.module_source_sha256 == sha(source / "module.cpp")
            and module.cmake_source_sha256 == sha(source / "CMakeLists.txt"),
            "addon was built from stale source or configuration")
    mapped_core(core)
    require(sha(core) == CORE_SHA, "core changed during load")
    return module


def add_input_arguments(parser):
    for key in ("receipt", "source", "core", "nanobind", "wheel"):
        parser.add_argument("--" + key, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("inputs", "certify"), required=True)
    add_input_arguments(parser)
    parser.add_argument("--addon")
    parser.add_argument("--compile-commands")
    parser.add_argument("--output-attestation")
    parser.add_argument("--admit-native-imports", action="store_true")
    args = parser.parse_args()
    if args.stage == "certify":
        require(args.admit_native_imports, "certification imports native code; explicit admission required")
        output = fresh_path(args.output_attestation)
    info = verify_inputs(args)
    if args.stage == "certify":
        check_interpreter(info)
        addon, compile_commands = absolute(args.addon), absolute(args.compile_commands)
        identity = addon_identity(addon, compile_commands, info)
        with reserve_output(output) as stream:
            try:
                native_identity(info)
                verify_linked(addon, info)
                require(verify_inputs(args) == info and addon_identity(addon, compile_commands, info) == identity,
                        "inputs or addon changed during certification")
            except BaseException as error:
                write_result(stream, {"schema": "storage-identity-build-attestation-v1", "status": "FAILED",
                                      "identity": identity, "error_type": type(error).__name__, "error": str(error)})
                raise
            write_result(stream, {"schema": "storage-identity-build-attestation-v1", "status": "VERIFIED",
                                  "identity": identity})
    print(json.dumps({"stage": args.stage, "software_provenance_only": True, **info}, sort_keys=True))


if __name__ == "__main__":
    main()
