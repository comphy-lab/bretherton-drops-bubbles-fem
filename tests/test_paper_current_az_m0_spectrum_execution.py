"""Synthetic AZ-child-to-m0 lifecycle integration; native imports stay blocked."""
from __future__ import annotations

import copy

import pytest
from test_paper_current_az_m0_spectrum import child, no_native_imports
from test_paper_current_m0_spectrum_execution import Backend as M0Double
from test_paper_stationary_reconstruction import write

from runners import paper_current_az_m0_spectrum as action


def prepared(f, tmp_path, monkeypatch):
    meta = tmp_path / "search-run" / "records"
    attempt = tmp_path / "search-run" / "attempts" / "attempt-0001"
    attempt.mkdir(parents=True)
    output = attempt / "runtime"
    component = {"head": "b" * 40, "commit": "b" * 40, "clean": True}
    monkeypatch.setattr(action.q.runner, "component_revision", lambda root=action.ROOT: component)
    # Source-gate behavior is exercised separately with its real predicate.
    # This integration test isolates the genuine combined parent validator.
    monkeypatch.setattr(action, "source_contract", lambda *args: None)
    policy = {"schema": action.SCHEMA, "action_id": "synthetic-az-m0-search",
        "parent": f.child_parent, "case": f.az_case_record, "output": str(output),
        "output_identity": {"mode": "absent", "parent": action.q.shared.directory_identity(attempt),
                            "directory": None},
        "not_after_utc": "2099-01-01T00:00:00Z", "search": copy.deepcopy(action.SEARCH),
        "backward_error_max": 1e-10, "source_commit": component["head"],
        "driver_sha256": action.q.runner.sha256_file(action.ROOT / action.DRIVER),
        "pyoomph_commit": f.environment["commit"],
        "native_core_sha256": f.environment["native_core"]["sha256"]}
    policy["attempt"] = write(attempt / "attempt.json", {"schema": action.SCHEMA + "/attempt",
        "action_id": policy["action_id"], "case": policy["case"], "output": policy["output"],
        "runner": str(action.ROOT / action.DRIVER),
        **{key: policy[key] for key in action.q.SOURCE_KEYS}})
    record = write(meta / "policy.json", policy)
    d = action.prepare(record, component=component, environment=f.environment)
    caps = dict.fromkeys(action.CAPS, 10**7)
    caps.update(eigensolve=1, matrix_assembly=1, factorization=1)
    reservation = write(meta / "reservation.json", {"schema": action.SCHEMA + "/reservation",
        "policy": record, "caps": caps, "whole_allowance_reserved": True,
        "decoder_limits": {"max_encoded_bytes": 4096, "max_decoded_bytes": 4096, "max_header_bytes": 1024},
        "resources": {"reservation_id": "synthetic", "host": "synthetic-only", "cpus": [0], "memory_bytes": 1024},
        "prior_expenditure": {"campaign": "UNKNOWN"}, "historical_totals": {"campaign": "UNKNOWN"},
        "not_after_utc": policy["not_after_utc"]})
    admission = write(meta / "admission.json", {"schema": action.SCHEMA + "/admission",
        "policy": record, "reservation": reservation, "not_after_utc": policy["not_after_utc"]})
    return d, admission


class AZInputM0Double(M0Double):
    def load(self, problem, d, state, companions):
        self.codec()
        assert state.read_text() == "synthetic AZ child, not a native state"
        self.calls.append("load")
        return [{"encoded_record_coverage": True, "software_double_only": True}]


def test_metadata_identity_and_exact_cli_bind_new_consumer(child, tmp_path, monkeypatch):
    d, admission = prepared(child, tmp_path, monkeypatch)
    argv = action.command_for(d, admission)
    assert argv[1] == str(action.ROOT / action.DRIVER)
    assert argv[2] == child.az_case_record["path"]
    assert d["parent"]["root"]["status"] == "CURRENT_AZ_CA_CHILD_WARM_COLD_QUALIFIED"
    assert d["metadata_checked"] and not d["native_admission"] and not d["binary_integrity_verified"]
    assert not d["policy"]["output_identity"]["directory"]


def test_full_synthetic_search_keeps_parent_type_and_original_nonclaims(child, tmp_path, monkeypatch):
    d, admission = prepared(child, tmp_path, monkeypatch)
    backend = AZInputM0Double()
    backend.d = d
    result = action.execute(d, admission, command=action.command_for(d, admission), backend=backend)
    assert result["native_qualified"] is True  # Synthetic lifecycle field only.
    assert result["producer_source"] == action.PRODUCER
    assert result["full_physical_serialized_visible_restoration"] is True
    assert backend.calls.count("search") == backend.calls.count("restore") == backend.released == 1
    assert result["ordinary_parent_eligible"] is result["mode_shapes_qualified"] is False
    assert result["finite_spectrum_complete"] is result["paper_comparison_qualified"] is False
    assert action.read(child.child_parent)["kind"] == "az_ca_child"


@pytest.mark.parametrize("fault", ["assembly", "factorization", "restore"])
def test_failed_synthetic_search_remains_unaccepted_and_restores(child, tmp_path, monkeypatch, fault):
    d, admission = prepared(child, tmp_path, monkeypatch)
    backend = AZInputM0Double(fault)
    backend.d = d
    with pytest.raises((ValueError, RuntimeError)):
        action.execute(d, admission, command=action.command_for(d, admission), backend=backend)
    assert backend.calls.count("search") == 1
    assert backend.calls.count("restore") == 1
