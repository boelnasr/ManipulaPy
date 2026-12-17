# TPU contract on Colab from CI — design

Status: owner decisions of 2026-12-13. Branch: `release/v1.5.0`.

## Why

The TPU evidence for a commit is the log of `scripts/run_tpu_contract_colab.py`,
which the owner runs by hand with `colab run --tpu v5e1`. Three facts keep it
out of CI today:

- The colab CLI's default sign-in is interactive OAuth, and its token store needs
  a keyring, which WSL lacks, so every run asks for a browser sign-in.
- GitHub-hosted runners have no TPU.
- The GCP route, `tpu-release.yml`, is blocked on TPU v5e quota.

The colab CLI also supports `--auth adc`: Application Default Credentials made
once with `gcloud auth application-default login --scopes=...`. Runs then need
no sign-in, so a self-hosted runner can drive the CLI while the TPU work happens
on Colab.

## Decisions

- A second self-hosted runner on the owner's machine, label `colab-tpu`, runs
  `.github/workflows/tpu-colab.yml`. Its single job, `tpu-axes-passed`, runs the
  driver through `colab --auth adc run --tpu v5e1 --timeout 900`, uploads the full
  log, and passes only if the log's last `RESULT:` line is `RESULT: PASS`.
- Triggers: `workflow_dispatch`, `workflow_call`, pushes to `release/**`, and
  pull requests that carry the `tpu` label (opened, synchronize, labeled). Never
  fork pull requests: the job has the GPU jobs' head-repository guard.
- A pull request tests its head commit, not the merge commit, which the driver's
  plain clone cannot check out.
- Superseded 2026-12-17: the check is now a publishing gate. `publish.yml`
  calls `tpu-release-gate.yml`, and the workflow also runs on pushes to `main`
  and `v*.*.*` tags. It is still not in branch protection.
- The job reads no GitHub secret. The credential lives only on the runner.

## Risks and guards

| Risk | Guard |
|---|---|
| The ADC file carries the `cloud-platform` scope: whoever reads it can act as the account on every Cloud project it can reach. | A dedicated Google account with no Cloud projects and no billing would keep the scope from reaching anything else, but a fresh one timed out in TPU allocation on its first run (it had 0.00 compute units; the owner's working account has a positive balance; the cause is not confirmed); the owner chose their own account (2026-12-14) and accepts that exposure. The runner runs as its own Linux user, so the GPU runner's jobs cannot read the file. Fork PRs never reach the runner; fork workflows also need approval for all outside collaborators. Revoke with `gcloud auth application-default revoke`. |
| Colab has no TPU capacity, or the account runs out of compute units. | The run fails with no `RESULT:` line and is re-run by hand. A non-gating check cannot block a release. `colab --auth adc usage` shows the balance. |
| A hung or killed run leaves the TPU VM assigned and spending units. | colab's 900 s idle timeout; a 45-minute `timeout --signal=INT`, so colab's `finally` releases the VM; no cancel-in-progress; the setup doc's `colab sessions` / `colab stop --all` check. |
| Flaky runs (network, allocation, XLA crashes). | The full log is uploaded on every outcome. The driver isolates crashing tests and probe cases. The check informs; it does not block. |
