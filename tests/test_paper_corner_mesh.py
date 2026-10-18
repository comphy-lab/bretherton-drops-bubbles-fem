"""Software contracts for explicit corner sizing; native meshing is mocked."""

import ast
import copy
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from problems import paper_bubble

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "validation/herradaEtAl_paper_model/cases"


@pytest.fixture
def mesh_module(monkeypatch):
    """Load only the mesh module against an explicit native API stand-in."""
    class TemplateMock:
        def __init__(self):
            self.gmsh_options = {}

        def get_problem(self):
            return self.problem

    for name in ["pyoomph", "pyoomph.meshes", "pyoomph.meshes.gmsh"]:
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["pyoomph.meshes.gmsh"].GmshTemplate = TemplateMock
    spec = importlib.util.spec_from_file_location("problems.corner_mesh_software_fixture", ROOT / "problems/paper_mesh.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configured(module, active=True):
    template = module.PaperCornerRefinedMesh(active=active)
    template.problem = SimpleNamespace(geometry=SimpleNamespace(r_tube=1.0))
    template.default_resolution = 0.08
    template._interface_size = 0.005
    template._grading_length = 0.24
    template._grading_points = np.array([[0.2, 2.0]])
    return template


def test_variant_case_changes_only_declared_numerical_template():
    original = paper_bubble.read_case(CASES / "h15-bo1p56.json")
    variant = paper_bubble.read_case(CASES / "h15-bo1p56-corner-q4.json")
    expected = copy.deepcopy(original)
    expected["mesh"]["template"] = "PaperCornerRefinedMesh"
    assert variant == expected
    assert (CASES / "h15-bo1p56.json").read_bytes() != (CASES / "h15-bo1p56-corner-q4.json").read_bytes()


@pytest.mark.parametrize("offset,expected", [(0, 0.02), (0.08, 0.05), (0.16, 0.08), (1.0, 0.08)])
def test_corner_quarter_size_grades_to_original_bulk_within_two_bulk_lengths(mesh_module, offset, expected):
    template = configured(mesh_module)
    assert template._graded_size(2, 1, 1.0 - offset, 0, 0) == pytest.approx(expected)


@pytest.mark.parametrize("active", [False, True])
def test_original_interface_grading_is_never_coarsened(mesh_module, active):
    template = configured(mesh_module, active)
    assert template._graded_size(2, 1, 0.2, 2.0, 0) == pytest.approx(0.005)
    assert template._graded_size(2, 1, 1.0, 0.0, 0) <= 0.08
    if not active:
        assert template._graded_size(2, 1, 1.0, 0.0, 0) == pytest.approx(0.08)


@pytest.mark.parametrize("active", [False, True])
def test_declared_floor_and_callback_persist_on_geometry_recreation(mesh_module, monkeypatch, active):
    def original_geometry(template):
        template.default_resolution = 0.08
        template.gmsh_options["Mesh.MeshSizeMin"] = 0.03
        template._mesh_size_callback = template._graded_size

    monkeypatch.setattr(mesh_module.PaperTwoPhaseMesh, "define_geometry", original_geometry)
    template = configured(mesh_module, active)
    for _ in range(2):
        template.define_geometry()
        assert template.gmsh_options["Mesh.MeshSizeMin"] == (0.01 if active else 0.03)
        assert template._mesh_size_callback.__self__ is template
        assert template.corner_refinement_active is active


@pytest.mark.parametrize("value", [None, 0, 1, "true", math.nan])
def test_variant_requires_boolean_activation(mesh_module, value):
    with pytest.raises(ValueError, match="activation must be boolean"):
        mesh_module.PaperCornerRefinedMesh(active=value)


def test_active_and_registered_templates_are_enabled_for_later_reload_clones():
    tree = ast.parse((ROOT / "problems/paper_bubble.py").read_text())
    native = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_native_problem_types")
    problem = next(node for node in native.body if isinstance(node, ast.ClassDef) and node.name == "PaperBubbleProblem")
    method = next(node for node in problem.body if isinstance(node, ast.FunctionDef) and node.name == "activate_corner_refinement")
    stub = ast.Module(body=[ast.ClassDef(name="ProblemMock", bases=[], keywords=[], body=[method], decorator_list=[])], type_ignores=[])
    class VariantMock:
        corner_refinement_active = False

    namespace = {"PaperCornerRefinedMesh": VariantMock}
    exec(compile(ast.fix_missing_locations(stub), "<software mock>", "exec"), namespace)  # noqa: S102 - local reviewed AST only
    current = VariantMock()
    registered = SimpleNamespace(corner_refinement_active=False, _get_template=lambda: current)
    instance = namespace["ProblemMock"]()
    instance._paper_mesh_template = registered
    instance.activate_corner_refinement()
    assert current.corner_refinement_active is True
    assert registered.corner_refinement_active is True


def test_original_geometry_and_full_polish_ast_are_preserved():
    base = "2bcf738d5b73f4c9d0f85969f3743f0eaca11b6e"
    for relative, names in [("problems/paper_mesh.py", ["PaperTwoPhaseMesh", "PaperTubeMesh"]),
                            ("problems/paper_bubble.py", ["polish_confined_state", "_bulk_viscous_stress", "phase_force_density"])]:
        original = ast.parse(subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), "show", base + ":" + relative]))
        current = ast.parse((ROOT / relative).read_text())
        for name in names:
            old = next(node for node in original.body if getattr(node, "name", None) == name)
            new = next(node for node in current.body if getattr(node, "name", None) == name)
            assert ast.dump(old, include_attributes=False) == ast.dump(new, include_attributes=False), name


def test_old_restart_source_guards_still_refuse_unaccounted_variant_change():
    from runners import run_paper_case

    original = subprocess.check_output(["git", "--no-optional-locks", "-C", str(ROOT), "show",
        "2bcf738d5b73f4c9d0f85969f3743f0eaca11b6e:problems/paper_bubble.py"])
    assert run_paper_case._physics_contract(original) != run_paper_case._physics_contract((ROOT / "problems/paper_bubble.py").read_bytes())
    # This is deliberately NOT an admission or a substitute for a validated transition.
    assert json.loads((CASES / "h15-bo1p56-corner-q4.json").read_text())["mesh"]["template"] == "PaperCornerRefinedMesh"


@pytest.mark.parametrize("native_failure", [False, True])
def test_force_remesh_bounds_attempts_before_native_dispatch_and_keeps_failures_spent(native_failure):
    tree = ast.parse((ROOT / "problems/paper_bubble.py").read_text())
    factory = next(node for node in tree.body if getattr(node, "name", None) == "_native_problem_types")
    problem = next(node for node in factory.body if isinstance(node, ast.ClassDef) and node.name == "PaperBubbleProblem")
    method = next(node for node in problem.body if getattr(node, "name", None) == "force_remesh")
    calls = []

    class BaseMock:
        def force_remesh(self, **kwargs):
            calls.append(kwargs)
            if native_failure:
                raise RuntimeError("native remesh failed")
            return "native result"

    stub = ast.Module(body=[ast.ClassDef(name="ProblemMock", bases=[ast.Name(id="BaseMock", ctx=ast.Load())],
        keywords=[], body=[method], decorator_list=[])], type_ignores=[])
    namespace = {"BaseMock": BaseMock}
    exec(compile(ast.fix_missing_locations(stub), "<software mock>", "exec"), namespace)  # noqa: S102 - local reviewed AST only
    instance = namespace["ProblemMock"]()
    active = SimpleNamespace(corner_refinement_active=False)
    instance._paper_mesh_template = SimpleNamespace(_get_template=lambda: active)
    instance.case = {"mesh": {"template": "PaperCornerRefinedMesh"}}
    instance.corner_remesh_attempts = 0
    instance._corner_transition_active = True
    with pytest.raises(RuntimeError, match="explicit grading activation"):
        instance.force_remesh()
    assert not calls and instance.corner_remesh_attempts == 0
    active.corner_refinement_active = True
    selected_domains, interpolator = {"liquid"}, object()
    for count in range(1, 4):
        if native_failure:
            with pytest.raises(RuntimeError, match="native remesh failed"):
                instance.force_remesh(selected_domains, 0, interpolator)
        else:
            assert instance.force_remesh(selected_domains, 0, interpolator) == "native result"
        assert instance.corner_remesh_attempts == count
    with pytest.raises(RuntimeError, match="exhausted three"):
        instance.force_remesh(selected_domains, 0, interpolator)
    assert len(calls) == 3
    assert all(call == {"only_domains": selected_domains, "num_adapt": 0,
                        "interpolator": interpolator} for call in calls)


def test_later_polish_stages_do_not_share_the_transition_cap():
    tree = ast.parse((ROOT / "problems/paper_bubble.py").read_text())
    factory = next(node for node in tree.body if getattr(node, "name", None) == "_native_problem_types")
    problem = next(node for node in factory.body if isinstance(node, ast.ClassDef) and node.name == "PaperBubbleProblem")
    method = next(node for node in problem.body if getattr(node, "name", None) == "force_remesh")
    polish = next(node for node in tree.body if getattr(node, "name", None) == "polish_confined_state")
    budget = next(node for node in polish.body if isinstance(node, ast.ClassDef) and node.name == "Budget")
    calls = []

    class BaseMock:
        def force_remesh(self, **kwargs):
            # Model the pinned hook dispatch through the genuine Budget methods.
            self.budget.actions_before_remeshing([])
            calls.append(kwargs)
            self.budget.actions_after_remeshing()
            return True

    stub = ast.Module(body=[ast.ClassDef(name="ProblemMock", bases=[ast.Name(id="BaseMock", ctx=ast.Load())],
        keywords=[], body=[method], decorator_list=[]), budget], type_ignores=[])
    namespace = {"BaseMock": BaseMock, "GenericProblemHooks": object, "initial_relaxation": 1.0}
    exec(compile(ast.fix_missing_locations(stub), "<software polish hook mock>", "exec"), namespace)  # noqa: S102
    instance = namespace["ProblemMock"]()
    instance.case = {"mesh": {"template": "PaperCornerRefinedMesh"}}
    instance._paper_mesh_template = SimpleNamespace(
        _get_template=lambda: SimpleNamespace(corner_refinement_active=True))
    instance._corner_transition_active = False
    instance.corner_remesh_attempts = 0
    for _stage in range(2):
        instance.budget = namespace["Budget"]()
        for _attempt in range(3):
            assert instance.force_remesh() is True
        with pytest.raises(RuntimeError, match="three-remesh budget"):
            instance.force_remesh()
    assert len(calls) == 6
    # Includes two failed fourth calls; attempts are never refunded.
    assert instance.corner_remesh_attempts == 8
