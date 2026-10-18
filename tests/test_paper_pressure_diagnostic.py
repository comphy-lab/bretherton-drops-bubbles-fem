"""Software contracts for the pressure diagnostic; native assembly is mocked."""
import copy
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "pressure_diagnostic", ROOT / "runners/run_paper_pressure_diagnostic.py")
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)
ORIGINAL_VALIDATE_RESTART = diagnostic.runner.validate_restart


def linear_trace(quadratic=False):
    radius = [0.0, 0.5, 1.0] if quadratic else [0.0, 1.0]
    return {"coordinate_x": radius, "coordinate_y": [0.0] * len(radius),
            "pressure": [1 + 2 * r for r in radius],
            "connectivity": [[0, 1, 2]] if quadratic else [[0, 1]],
            "element_types": [2 if quadratic else 1]}


@pytest.mark.parametrize("quadratic", [False, True])
def test_axisymmetric_linear_pressure_has_independent_exact_integral(quadratic):
    result = diagnostic.integrate_lower(linear_trace(quadratic), math.pi)
    assert result["area"] == pytest.approx(math.pi)
    assert result["pressure_mean"] == pytest.approx(7 / 3)
    assert result["pressure_rms"] ** 2 == pytest.approx(17 / 3)
    assert result["max_abs_pressure"] == 3


@pytest.mark.parametrize("damage,match", [
    ("nonfinite", "nonfinite"), ("curve", "planar"),
    ("duplicate", "duplicate"), ("area", "area differs"),
    ("nonlinear_pressure", "not P1"), ("bad_node", "node index"),
])
def test_invalid_pressure_traces_refuse(damage, match):
    fields = linear_trace(True)
    area = math.pi
    if damage == "nonfinite":
        fields["pressure"][0] = math.nan
    elif damage == "curve":
        fields["coordinate_y"][1] = 0.01
    elif damage == "duplicate":
        fields["connectivity"] *= 2
        fields["element_types"] *= 2
    elif damage == "area":
        area *= 2
    elif damage == "nonlinear_pressure":
        fields["pressure"][1] += 0.01
    elif damage == "bad_node":
        fields["connectivity"][0][1] = 99
    with pytest.raises(ValueError, match=match):
        diagnostic.integrate_lower(fields, area)


def test_disconnected_lower_chains_refuse():
    fields = {"coordinate_x": [0.0, 0.2, 0.8, 1.0], "coordinate_y": [0.0] * 4,
              "pressure": [1.0] * 4, "connectivity": [[0, 1], [2, 3]],
              "element_types": [1, 1]}
    with pytest.raises(ValueError, match="simple chain"):
        diagnostic.integrate_lower(fields, math.pi)


def failed_summary():
    return {"scientific_status": "checks_failed", "completion_reached": False,
            "phase_completion_reached": False, "bond": 0.6,
            "lower_pressure_rms": 1.2e-6, "stationary_residual_linf": 1e-12,
            "checks": {"stationary": True, "lower_static_pressure": False, "flux": True,
                       "volume": True, "volume_integrals": True},
            "stationary_phase": {"verified_checkpoint": {"bond_index": 6, "bond": 0.6}}}


def restart():
    return {"stage": {"kind": "completed_polish", "bond_index": 6, "bond": 0.6}}


def test_explicit_failed_parent_remains_unqualified():
    diagnostic.validate_failed_summary(failed_summary(), restart())


@pytest.mark.parametrize("damage,match", [("passing", "explicitly unqualified"),
    ("target", "explicitly unqualified"), ("wrong_stage", "sampled stage"),
    ("missing_gate", "other four"), ("nan", "invalid parent measure")])
def test_failed_parent_validation_rejects_ambiguous_or_mismatched_summary(damage, match):
    summary = failed_summary()
    if damage == "passing":
        summary["scientific_status"] = "phase_checks_passed"
    elif damage == "target":
        summary["completion_reached"] = True
    elif damage == "wrong_stage":
        summary["stationary_phase"]["verified_checkpoint"]["bond_index"] = 5
    elif damage == "missing_gate":
        del summary["checks"]["flux"]
    elif damage == "nan":
        summary["lower_pressure_rms"] = math.nan
    with pytest.raises(ValueError, match=match):
        diagnostic.validate_failed_summary(summary, restart())


@pytest.mark.parametrize("mutate", [False, True])
@pytest.mark.parametrize("fault", [None, "rms", "parent", "mean", "residual"])
def test_inspection_never_solves_and_detects_native_state_mutation(tmp_path, monkeypatch, mutate, fault):
    class NativeMock:
        def __init__(self):
            self.signature = {"fields": "unchanged", "pins": "unchanged"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def set_output_directory(self, value):
            self.output = value

        def set_linear_solver(self, value):
            assert value == "superlu"

        def set_c_compiler(self, value):
            assert value == "system"

        def initialise(self):
            return None

        def observable(self, name, domain):
            assert domain == "liquid/lower"
            return {"area": math.pi, "pressure": math.pi * 7 / 3 + (1 if fault == "mean" else 0),
                    "pressure_squared": math.pi * 17 / 3 + (1 if fault == "rms" else 0)}[name]

        def solve(self, *args, **kwargs):
            raise AssertionError("diagnostic called nonlinear solver")

        def remesh(self, *args, **kwargs):
            raise AssertionError("diagnostic remeshed")

        def solve_eigenproblem(self, *args, **kwargs):
            raise AssertionError("diagnostic solved an eigenproblem")

    problem = NativeMock()
    monkeypatch.setattr(diagnostic.model, "build_problem", lambda *args, **kwargs: problem)
    monkeypatch.setattr(diagnostic.model, "_load_stationary_restart", lambda *args: None)
    monkeypatch.setattr(diagnostic.model, "_stationary_state_signature",
                        lambda *args: copy.deepcopy(problem.signature))
    monkeypatch.setattr(diagnostic.model, "_stationary_residual",
                        lambda *args: math.nan if fault == "residual" else 1e-12)

    def extract(current):
        if mutate:
            current.signature["pins"] = "changed"
        return linear_trace()

    monkeypatch.setattr(diagnostic, "extract_lower", extract)
    source = tmp_path / "input.json"
    source.write_text("{}"); original = source.read_bytes()
    records = [{"path": str(source), "sha256": diagnostic.runner.sha256_file(source)}]
    output = tmp_path / "output"; output.mkdir()
    case = {"physics": {"bond": 1.56}}
    summary = {"lower_pressure_rms": math.sqrt(17 / 3), "stationary_residual_linf": 1e-12}
    if fault == "parent":
        summary["lower_pressure_rms"] += 0.1
    if mutate or fault is not None:
        match = "state signature" if mutate else {"rms": "independent RMS", "parent": "parent failure",
            "mean": "independent means", "residual": "invalid loaded stationary residual"}[fault]
        with pytest.raises(ValueError, match=match):
            diagnostic.inspect_state(case, restart(), summary, records, output)
        assert not (output / "diagnostic-result.json").exists()
    else:
        result = diagnostic.inspect_state(case, restart(), summary, records, output)
        assert result["parent_remains_unqualified"] is True
        assert result["solve_remesh_time_eigen_operations"] == 0
        assert json.loads((output / "diagnostic-result.json").read_text())["diagnostic_only"]
    assert source.read_bytes() == original


def test_check_path_avoids_native_inspection_and_output(tmp_path, monkeypatch):
    output = tmp_path / "new-output"
    monkeypatch.setattr(diagnostic, "preflight", lambda options: ({}, {}, {}, {}, {}, []))
    monkeypatch.setattr(diagnostic, "inspect_state",
                        lambda *args: pytest.fail("--check invoked native inspection"))
    monkeypatch.setattr(diagnostic.runner, "validate_output_path", lambda path: path)
    assert diagnostic.main(["case.json", "--restart-from", "resume.json",
                            "--inspect-failed-pressure", "--out", str(output), "--check"]) == 0
    assert not output.exists()


@pytest.mark.parametrize("field", ["checks", "stationary_phase"])
def test_malformed_summary_sections_refuse(field):
    summary = failed_summary()
    summary[field] = None
    with pytest.raises(ValueError, match="invalid parent checks or phase"):
        diagnostic.validate_failed_summary(summary, restart())


def test_quadratic_midpoint_must_be_geometric_midpoint():
    fields = linear_trace(True)
    fields["coordinate_x"][1] = 0.4
    with pytest.raises(ValueError, match="nonuniform quadratic"):
        diagnostic.integrate_lower(fields, math.pi)


@pytest.mark.parametrize("cycle", [False, True])
def test_overlapping_or_disconnected_edges_refuse(cycle):
    fields = {"coordinate_x": [0.0, 1.0, 0.5, 1.5], "coordinate_y": [0.0] * 4,
              "pressure": [1.0] * 4, "connectivity": [[0, 1], [1, 2], [2, 3]],
              "element_types": [1, 1, 1]}
    if cycle:
        fields["connectivity"] = [[0, 1], [2, 3], [3, 4], [4, 2]]
        fields["coordinate_x"].append(1.2)
        fields["coordinate_y"].append(0.0)
        fields["pressure"].append(1.0)
        fields["element_types"].append(1)
    with pytest.raises(ValueError, match="disconnected port" if cycle else "overlapping"):
        diagnostic.integrate_lower(fields, math.pi)


@pytest.fixture
def parent_fixture(tmp_path, monkeypatch):
    # Native/source/environment validators are mocked; this fixture exercises input custody.
    runtime = tmp_path / "parent"
    runtime.mkdir()
    case_path = tmp_path / "case.json"
    case = {"case_id": "pressure_fixture", "physics": {"problem": "finite_gas_bubble"},
            "tolerances": {"pressure_boundary_absolute": 1e-6}, "nondimensionalization": {}}
    case_path.write_text(json.dumps(case))
    packet = runtime / "resume.json"
    packet.write_text("{}")
    state = runtime / "state.dump"
    state.write_text("software fixture only")
    manifest = runtime / "run-manifest.json"
    manifest.write_text("{}")
    summary = failed_summary()
    summary["stationary_phase"]["verified_checkpoint"]["resume_packet"] = "resume.json"
    summary_path = runtime / "summary.json"
    summary_path.write_text(json.dumps(summary))
    resumed = restart()
    for key, path in [("packet", packet), ("state", state), ("parent_manifest", manifest)]:
        resumed[key] = {"path": str(path), "sha256": diagnostic.runner.sha256_file(path)}
    resumed["meshes"] = []
    monkeypatch.setattr(diagnostic.model, "read_case", lambda path: json.loads(path.read_text()))
    monkeypatch.setattr(diagnostic.runner, "component_revision", lambda: {"commit": "a" * 40})
    monkeypatch.setattr(diagnostic.runner, "require_clean_source", lambda value: None)
    monkeypatch.setattr(diagnostic.runner, "pyoomph_revision", lambda: {"commit": "b" * 40})
    monkeypatch.setattr(diagnostic.runner, "require_pinned_environment", lambda value: None)
    monkeypatch.setattr(diagnostic.runner, "_git", lambda *args: Path(diagnostic.__file__).read_bytes())
    monkeypatch.setattr(diagnostic.runner, "validate_restart", lambda *args, **kwargs: resumed)
    options = SimpleNamespace(case=case_path, restart_from=packet)
    return options, summary_path, summary, tmp_path / "output"


@pytest.mark.parametrize("damage,match", [("other_packet", "another checkpoint"),
    ("missing", "missing regular"), ("symlink", "missing regular"),
    ("passes_gate", "unchanged case gate"), ("case_changes", "case changed"),
    ("summary_changes", "parent input changed")])
def test_preflight_refuses_wrong_or_changed_input(parent_fixture, monkeypatch, damage, match):
    options, summary_path, summary, _ = parent_fixture
    if damage == "other_packet":
        summary["stationary_phase"]["verified_checkpoint"]["resume_packet"] = "other.json"
    elif damage == "passes_gate":
        summary["lower_pressure_rms"] = 1e-7
    summary_path.write_text(json.dumps(summary))
    if damage == "missing":
        summary_path.unlink()
    elif damage == "symlink":
        target = summary_path.with_name("actual-summary.json")
        summary_path.rename(target)
        summary_path.symlink_to(target)
    elif damage == "case_changes":
        def changed(path):
            value = json.loads(path.read_text())
            path.write_text("{}")
            return value
        monkeypatch.setattr(diagnostic.model, "read_case", changed)
    elif damage == "summary_changes":
        validate = diagnostic.validate_failed_summary
        def changed(value, resumed):
            validate(value, resumed)
            summary_path.write_text("{}")
        monkeypatch.setattr(diagnostic, "validate_failed_summary", changed)
    with pytest.raises(ValueError, match=match):
        diagnostic.preflight(options)


@pytest.mark.parametrize("failure,code", [(RuntimeError("native failure"), 1),
    (KeyboardInterrupt(), 130), (SystemExit(0), 1), (None, 0)])
def test_main_records_terminal_failure_or_success_and_refuses_continuation(parent_fixture, monkeypatch, failure, code):
    options, _, _, output = parent_fixture
    def inspect(*args):
        if failure is not None:
            raise failure
        return {"native": {}}
    monkeypatch.setattr(diagnostic, "inspect_state", inspect)
    assert diagnostic.main([str(options.case), "--restart-from", str(options.restart_from),
        "--inspect-failed-pressure", "--out", str(output)]) == code
    manifest_path = output / "run-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["diagnostic_only"] and manifest["parent_remains_unqualified"]
    assert manifest["case_file"] == str(options.case.resolve())
    assert manifest["case_sha256"] == diagnostic.runner.sha256_file(options.case)
    assert "case_path" not in manifest  # Required by production validate_restart; no shared-source patch.
    packet = output / "fabricated-resume.json"
    packet.write_text(json.dumps({"schema": diagnostic.runner.RESUME_SCHEMA,
        "parent_manifest": {"path": str(manifest_path), "sha256": diagnostic.runner.sha256_file(manifest_path)},
        "case_sha256": manifest["case_sha256"]}))
    # Call the real validator, bypassing the fixture's mocked restart validator.
    with pytest.raises(ValueError, match="canonical case path"):
        ORIGINAL_VALIDATE_RESTART(packet, json.loads(options.case.read_text()), manifest["case_sha256"],
            component={}, environment={}, azimuthal_stability=False)
    rows = [json.loads(line) for line in (output / "progress.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == ("failure" if failure is not None else "diagnostic_completed")
    if failure is not None:
        record = json.loads((output / "diagnostic-failure.json").read_text())
        assert record["error_type"] == type(failure).__name__
        assert record["parent_remains_unqualified"] is True
