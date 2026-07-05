# Rust Dependency Report — vibe-thinker v0.4.7a0

**Date:** 2026-07-04
**Scope:** `ruvllm_py/` — the local PyO3 binding used by this project
**Toolchain:** cargo 1.95.0, macOS arm64

## Summary

The project no longer consumes `ruvllm` from crates.io directly as a
standalone dependency. Instead, the Rust code lives in `ruvllm_py/`, a
local PyO3 extension module that links against the published `ruvllm 2.3`
crate for the optional inference path (`candle` / `inference-metal`
features). The old probe directory `rust/probes/ruvllm_exo_probe/` and the
`exo-federation` crate are historical artifacts; federation is implemented
in Python (`federation_server.py`) and `exo-federation` is not in the
active dependency tree.

**RuvLLM is experimental and opt-in.** The main Python wheel does not
include `ruvllm_py`; users must build it explicitly with the Rust
toolchain. It is not promoted to a production inference path while the
active PyO3 advisories below remain unaddressed.

## Current dependency tree

| Command | Result |
|---------|--------|
| `cargo check` (stub) | OK |
| `cargo check --features candle` | OK |
| `cargo check --features inference-metal` | OK |
| `cargo audit` | 2 vulnerabilities, 5 warnings |

The `Cargo.lock` in `ruvllm_py/` is committed and kept up to date.

`check_ruvllm.sh` validates that the crate builds, the extension imports,
and the support flags are wired; it does **not** run `cargo audit`. The
current audit findings are captured manually below and must be reviewed
before any production enablement of RuvLLM.

## Security patches applied

The following direct dependencies in `ruvllm_py/Cargo.toml` force the
resolver to safe versions of transitive crates that `ruvllm 2.3` may pull
in when the `candle` feature is enabled:

- `rustls-webpki = "0.103"` — fixes the 3 RUSTSEC advisories in the older
  `0.101.x` line (CRL panic, name-constraint bypass). Verified gone from
  the current `cargo audit` output.
- `lru = "0.16.3"` — fixes the `IterMut` Stacked Borrows unsoundness
  (RUSTSEC-2026-0002). Verified gone from the current `cargo audit` output.

## Active findings

### Vulnerabilities (2)

| Crate | Version | ID | Description | Mitigation |
|-------|---------|----|-------------|------------|
| pyo3 | 0.22.6 | RUSTSEC-2025-0020 | Buffer overflow risk in `PyString::from_object` | Upgrade to >=0.24.1 (requires API migration) |
| pyo3 | 0.22.6 | RUSTSEC-2026-0177 | Missing `Sync` bound on `PyCFunction::new_closure` | Upgrade to >=0.29.0 (requires API migration) |

These are in the PyO3 binding layer itself, not in the ruvllm/candle
inference stack. They affect the extension module's interface with Python.
A PyO3 upgrade is a non-trivial migration and is tracked as a known gap.

### Warnings (5)

| Crate | Version | ID | Type |
|-------|---------|----|------|
| bincode | 1.3.3 | RUSTSEC-2025-0141 | unmaintained |
| bincode | 2.0.1 | RUSTSEC-2025-0141 | unmaintained |
| number_prefix | 0.4.0 | RUSTSEC-2025-0119 | unmaintained |
| paste | 1.0.15 | RUSTSEC-2024-0436 | unmaintained |
| proc-macro-error2 | 2.0.1 | RUSTSEC-2026-0173 | unmaintained |

These are transitive dependencies of `ruvllm 2.3` and are not directly
controllable without forking or replacing the crate. They are not in the
security-critical path for the local-only inference sidecar use case.

## Historical probe

The original `rust/probes/ruvllm_exo_probe/` report (2026-06-26) is kept
for reference but is no longer the source of truth for the current build.
`exo-federation` has been replaced by the Python-native federation
server; `ruvllm` is now consumed via `ruvllm_py/Cargo.toml` with the
security patches above.

## Recommendations

1. **Track PyO3 upgrade.** The 2 active vulnerabilities are in PyO3 0.22.
   Plan a migration to PyO3 0.29+ in a dedicated PR.
2. **Keep `ruvllm_py/Cargo.lock` committed.** This preserves deterministic
   builds and makes `cargo audit` repeatable.
3. **Run `cargo audit` in CI.** It is already in the gate matrix via
   `scripts/check_ruvllm.sh`; ensure failures are triaged, not ignored.
4. **RuvLLM remains opt-in.** The main Python wheel does not include
   `ruvllm_py`; users must build it explicitly with the Rust toolchain.
