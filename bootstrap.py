"""Stdlib-only embedding entry. Direct CLI use is deliberately frozen STOP.

ROOT imports this capsule by a source-pinned trusted launch mechanism, passes
request bytes already held in memory and supplies its real callable/capability.
No auth module path, executable name, bearer vault or credential is read here.
"""
from __future__ import annotations


def entry(request_bytes=None, *, trusted_ROOT_authenticator=None, capability=None, parent=False):
    # Refuse even before importing the local library if the external boundary is absent.
    if not callable(trusted_ROOT_authenticator) or capability is None:
        raise RuntimeError("STOP: explicitly supplied trusted ROOT authenticator/capability required")
    if type(request_bytes) is not bytes:
        raise RuntimeError("STOP: bounded in-memory request bytes required; no request path is opened")
    # This is a fixed local library name, never selected by untrusted request JSON.
    if parent is not False:
        raise RuntimeError("STOP: launcher owns wait4; ROOT owns manual closeout")
    from base_caller import child_entry
    return child_entry(request_bytes, root_authenticator=trusted_ROOT_authenticator, capability=capability)


if __name__ == "__main__":
    raise SystemExit("STOP: this private source capsule has no standalone native admission CLI")
