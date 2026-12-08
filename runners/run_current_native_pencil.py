"""Run one externally admitted current-order native-pencil diagnostic.

The controller supplies immutable bootstrap and launch bindings. This entry
point creates provenance first, then delegates to the fixed bootstrap worker.
It changes no model equation, case parameter or source-component policy.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read_pin(pin):
    path = Path(pin['path'])
    if not path.is_absolute() or path.resolve(strict=True) != path or path.is_symlink():
        raise RuntimeError('noncanonical binding pin')
    before = path.stat()
    if before.st_size != pin['bytes'] or before.st_size > 268435456:
        raise RuntimeError('binding extent mismatch')
    data = path.read_bytes()
    after = path.stat()
    if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
        (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) or
        hashlib.sha256(data).hexdigest() != pin['sha256']):
        raise RuntimeError('binding changed or hash mismatch')
    return data


def write_exclusive(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class BootstrapAccount:
    def __init__(self, limits, cpu_seconds, wall_seconds):
        if set(limits) != {'bootstrap_read_bytes', 'bootstrap_write_bytes'}:
            raise RuntimeError('unsupported bootstrap counter namespace')
        if any(type(v) is not int or v <= 0 for v in limits.values()):
            raise RuntimeError('finite bootstrap limits required')
        self.limits, self.used = dict(limits), dict.fromkeys(limits, 0)
        self.cpu_seconds, self.wall_seconds = cpu_seconds, wall_seconds
        self.cpu0, self.wall0 = time.process_time(), time.monotonic()
    def check(self):
        if time.process_time()-self.cpu0 > self.cpu_seconds or time.monotonic()-self.wall0 > self.wall_seconds:
            raise RuntimeError('bootstrap time exhausted')
    def debit(self, key, amount):
        self.check()
        if key not in self.used or type(amount) is not int or amount < 0 or self.used[key]+amount > self.limits[key]:
            raise RuntimeError('bootstrap counter exhausted')
        self.used[key] += amount


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bootstrap-manifest', type=Path, required=True)
    options = parser.parse_args()
    case_path = options.case.resolve(strict=True)
    case_bytes = case_path.read_bytes()
    case = json.loads(case_bytes)
    binding_path = options.bootstrap_manifest.resolve(strict=True)
    binding = json.loads(binding_path.read_bytes())
    if binding.get('schema') != 'root-native-wrapper-binding-v1':
        raise RuntimeError('unsupported wrapper binding')
    launch = json.loads(read_pin(binding['launch_manifest']))
    if (launch['case']['path'] != str(case_path) or launch['case']['sha256'] != hashlib.sha256(case_bytes).hexdigest()
            or launch['case_id'] != case['case_id']):
        raise RuntimeError('one exact launch case required')
    runner = Path(__file__).resolve()
    if launch['runner']['path'] != str(runner) or launch['runner']['sha256'] != hashlib.sha256(runner.read_bytes()).hexdigest():
        raise RuntimeError('launch runner mismatch')
    component = runner.parent.parent
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=component, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=component, text=True)
    if dirty or commit != launch['fem_commit']:
        raise RuntimeError('model component revision changed')
    distribution = importlib.metadata.distribution('pyoomph')
    direct = json.loads(distribution.read_text('direct_url.json') or '{}')
    pycommit = direct.get('vcs_info', {}).get('commit_id')
    if pycommit != launch['pyoomph_commit']:
        raise RuntimeError('installed pyoomph commit mismatch')
    output = options.out.absolute()
    if output.resolve(strict=True) != output or not output.is_dir() or any(output.iterdir()):
        raise RuntimeError('fresh empty output directory required')
    if Path.cwd().resolve() != output.parent or output.name != 'runtime':
        raise RuntimeError('attempt working directory and runtime output required')
    manifest = dict(schema='pyoomph-runner-manifest-v1', case_file=str(case_path),
        case_sha256=hashlib.sha256(case_bytes).hexdigest(), case_id=case['case_id'],
        case_fields_used=['physics', 'mesh', 'geometry', 'nondimensionalization', 'boundaries',
                          'closure', 'pressure', 'tolerances'], units=case['nondimensionalization'],
        argv=sys.argv, runner=dict(path=str(runner), sha256=launch['runner']['sha256']),
        component_commit=commit, pyoomph=dict(version=distribution.version,
        url=direct.get('url'), commit=pycommit),
        study='single-current-order-zero-shift-native-pencil',
        diagnostic_root=str(output.parent),
        runner_status='EXPERIMENTAL_HASH_BOUND_MODEL_TRACKED_CLEAN',
        physics_or_MODE_certificate=False)
    write_exclusive(output/'run-manifest.json', manifest)
    write_exclusive(output/'progress.jsonl', dict(phase='waiting_for_native_admission',
        scientific_problem_entries=0, pencil_assemblies=0, physical_MODE=False))
    source = read_pin(binding['bootstrap_source'])
    spec = importlib.util.spec_from_file_location('root_native_bootstrap', binding['bootstrap_source']['path'])
    if spec is None or spec.loader is None:
        raise RuntimeError('bootstrap source spec unavailable')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    account = BootstrapAccount(binding['bootstrap_account_limits'],
                               binding['bootstrap_cpu_seconds'], binding['bootstrap_wall_seconds'])
    result = module.worker_held_notice_then_wait(run_root=str(output.parent),
        bootstrap_manifest_pin=binding['bootstrap_manifest'], account=account)
    write_exclusive(output/'LOCAL-HANDOFF.json', result)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
