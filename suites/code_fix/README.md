# Phase 2: Code-Fix Task Suite (Harbor / Terminal-Bench Style)

This suite demonstrates StatEval's Phase 2 execution path:
- Isolated workspace snapshots executed inside `DockerSandboxRunner` (network disabled, CPU & RAM capped, automatic temp-dir cleanup; falls back cleanly to isolated temp subprocess when Docker is unavailable in local dev/tests).
- `PytestHiddenVerifier` runs hidden test suites (`hidden_tests/`) that are never exposed in `TaskPublic`.

Run the verifier audit on the scaffold:
```bash
stateval validate-suite suites/code_fix
```
