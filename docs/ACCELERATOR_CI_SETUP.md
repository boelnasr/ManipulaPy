# Accelerator CI Setup — GPU and TPU

Operational runbook for bringing the GPU and TPU release gates online.

The workflows are already written and committed. Nothing in this document asks
you to author CI. What is missing is infrastructure: a labelled self-hosted
runner with a real NVIDIA device, and a Google Cloud project wired to GitHub
through Workload Identity Federation.

`CONTRIBUTING.md` is the canonical policy reference for both gates — the exact
IAM roles, the provider attribute condition, and the fail-closed rules live
there. This document is the sequencing and verification layer on top of it. If
the two ever disagree, `CONTRIBUTING.md` wins and this file is the stale one.

---

## Why this blocks the release

`publish.yml` declares `needs: [build, gpu-release-gate, tpu-release-gate]`.
The GPU gate queries the check-runs API for a successful `gpu-axes-passed` on the
exact release SHA, and the TPU gate does the same for `tpu-axes-passed`.
That marker is produced only by `gpu-axes-passed` in `test.yml`, which requires
all three self-hosted CUDA jobs to pass.

With `GPU_RUNNER_ENABLED` unset, those jobs are skipped at the job boundary.
A skipped marker is not evidence, so the gate fails closed and `publish` never
runs.

Phase 1 is now complete: the runner is registered, `GPU_RUNNER_ENABLED=true`,
and every job including the three CUDA axes is green. Phase 2 is not — the
`v5litepod-1` quota is not granted, so `tpu-release.yml` is **not** in
`publish.yml`'s `needs` and runs on `workflow_dispatch` only. It may replace the
TPU gate later; `tpu-release.yml` calls the same `gpu-release-gate.yml`, so the
GPU requirement is unaffected either way.

TPU evidence is produced by the Colab route instead: `tpu-colab.yml` runs the
TPU contract on a Colab TPU v5e from a self-hosted runner while
`TPU_RUNNER_ENABLED` is `true`, with no interactive sign-in (see
[Colab TPU runner](#colab-tpu-runner-required-for-publishing)). Its
`tpu-axes-passed` check-run gates publishing through `tpu-release-gate.yml`,
like `gpu-axes-passed`; while the runner is off, `publish` never runs.

There is a second reason worth naming. CuPy has never executed anywhere in this
project — not in CI, not locally. Phase 1's stated acceptance is "existing suite
green on NumPy **and CuPy**", and only the NumPy half has ever run. Task 4 also
recorded a known CuPy/NumPy divergence (`np.errstate` is a no-op for CuPy) and
deferred validation to GPU CI. Standing up the runner is what closes that.

---

## Phase 0 — TPU quota (do this first, today)

Everything else in this document takes minutes. This one takes days, and
nothing downstream can be tested until it lands.

Cloud console → **IAM & Admin → Quotas** → filter service `TPU API`, region
`europe-west4`. Request TPU v5e (`v5litepod`) chip quota in **`europe-west4-b`**.
One chip is enough for `v5litepod-1`.

`tpu-release.yml` hard-asserts the zone:

```yaml
test "$TPU_ZONE" = europe-west4-b
```

Quota granted in any other zone is unusable without editing the workflow. New
projects commonly show zero TPU v5e quota and the grant is manual.

While you wait, do Phase 1. It is independent and delivers value on its own.

---

## Phase 1 — Self-hosted GPU runner

### 1.1 Confirm the host qualifies

The three CUDA jobs are fail-closed: each asserts a live device before running
tests, and each pipes results through `scripts/assert_junit_no_skips.py`, so a
skipped test is treated as a failure. Do not attach the `gpu` label to a machine
that cannot satisfy these.

Verify on the intended host:

```bash
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
ls /dev/nvidia*
python -c "import torch; print(torch.cuda.is_available())"
python -c "from numba import cuda; print(cuda.is_available())"
```

Requirements: NVIDIA driver 580 or newer, visible `/dev/nvidia*`, compute
capability ≥ 7.5 (Turing or newer), Python 3.12 available, and roughly 20 GB
free disk — the three jobs install the hash-locked files
`.github/requirements/gpu-cupy.txt`, `.github/requirements/test-torch.txt` and
`.github/requirements/gpu-jax.txt`, then the project with `--no-deps`. No job
creates a virtual environment; each uses the interpreter from its
`actions/setup-python` step. To reproduce a job, install its lock with
`--require-hashes`, not the extras. Both floors come from the
`torch-cuda` lock, which installs PyTorch built for CUDA 13.2: it runs on
drivers ≥ 580 (CUDA 13 minor-version compatibility) and not on Maxwell, Pascal
or Volta GPUs, which CUDA 13's libraries dropped. The `jax-cuda` wheels are
CUDA 12.9.

PyTorch and JAX ship their own CUDA runtime in their wheels; for them the
driver is what matters. **CuPy does not.** `cupy-cuda12x` loads NVRTC
(`libnvrtc.so.12`) and the CUDA headers from a system **CUDA 12 toolkit** to
compile its kernels at run time. Without one, `cupy-gpu` fails at "Assert a live
CUDA device" with `CuPy failed to load libnvrtc.so.12`. Install toolkit 12.x,
version 12.8 or newer for Blackwell (sm_120) GPUs. CuPy finds `/usr/local/cuda`
automatically. On WSL use NVIDIA's **WSL-Ubuntu** repository and install only
`cuda-toolkit-12-<minor>`, never the `cuda` or `cuda-drivers` meta-packages:
the Windows driver provides `libcuda` there.

`optional-deps` builds pybullet from source when no wheel matches the runner's
Python, so the host also needs `g++` (`build-essential`).

> **Verified on the primary dev machine (2026-08-08):** RTX 3060 Laptop, driver
> 580.173.02, compute capability 8.6, `/dev/nvidia*` present,
> `torch.cuda.is_available()` → `True` with a real matmul, `numba.cuda` →
> `True`. CuPy is not installed but is a single `pip install cupy-cuda12x` away.
> This host qualifies as the runner.

### 1.2 Register the runner

Settings → Actions → Runners → **New self-hosted runner**, and follow the
download and `config.sh` commands shown on that page. Use the commands GitHub
displays rather than a copied version string — the runner version moves, and a
stale tarball URL fails with a confusing 404.

At the **labels** prompt, add `gpu`.

That label is the entire contract. The jobs select on:

```yaml
runs-on: [self-hosted, gpu]
```

Install as a service so it survives logout:

```bash
sudo ./svc.sh install
sudo ./svc.sh start
sudo ./svc.sh status
```

### 1.3 Do not poison the runner environment

The GPU jobs set `NUMBA_DISABLE_CUDA=0` and `MANIPULAPY_FORCE_CPU=0`. A
service-level export wins over the job-level value, and every device assertion
then fails closed.

Check the service environment does **not** export any of:

- `NUMBA_DISABLE_CUDA=1`
- `MANIPULAPY_FORCE_CPU=1`
- `CUDA_VISIBLE_DEVICES=-1` or `CUDA_VISIBLE_DEVICES=""`

This is easy to get wrong on a machine also used for local development, because
the repo's own test commands set `NUMBA_DISABLE_CUDA=1` deliberately. Hosted CPU
jobs and the TPU job keep that variable at `1` on purpose.

### 1.4 Enable the jobs

Settings → Secrets and variables → Actions → **Variables**:

| variable | value |
| --- | --- |
| `GPU_RUNNER_ENABLED` | `true` |

Set it to `true` only while the labelled runner is online. Leave it unset or
`false` for ordinary work — GitHub cannot evaluate an in-job device probe until
an offline runner has already been assigned, so this variable is the assignment
precondition, not a fallback.

Every GPU job also requires the PR head repository to equal
`boelnasr/ManipulaPy`, so these jobs skip fork pull requests. That does not
keep a fork's own workflow off the runner: the fork-workflow approval policy
does (see [Colab TPU runner](#colab-tpu-runner-required-for-publishing)).

### 1.5 Verify

Open or update a pull request into `main` (`test.yml` also runs on pushes to
`main`, `develop`, `release/v1.4` and `v*.*.*` tags) and confirm all four
previously-skipped jobs now run:

```bash
gh api repos/boelnasr/ManipulaPy/actions/runs/<RUN_ID>/jobs \
  -q '.jobs[] | "\(.conclusion)\t\(.name)"'
```

Expected:

```
success  cupy-gpu
success  torch-cuda
success  jax-cuda
success  gpu-axes-passed
```

`gpu-axes-passed` asserts all three are `success`; it does not pass on partial
results.

---

## Phase 2 — Google Cloud TPU gate

This phase is blocked on the `v5litepod-1` quota (Phase 0). Until it is
granted, TPU evidence comes from the Colab route (`tpu-colab.yml`, see
[Colab TPU runner](#colab-tpu-runner-required-for-publishing)), and nothing here
gates publication. The steps below stay as the plan for when the quota arrives.

### 2.1 Project and billing

```bash
gcloud projects create manipulapy-ci --name="ManipulaPy CI"
gcloud billing projects link manipulapy-ci --billing-account=<BILLING_ACCOUNT_ID>
```

Billing must be attached before the TPU API will enable.

### 2.2 One-time IAM and federation setup

Run the block in `CONTRIBUTING.md` under **Google Cloud TPU release gate**,
in Cloud Shell, with an account allowed to configure IAM and billing. It:

- enables `compute`, `tpu`, `iamcredentials` and `sts` APIs;
- creates the `manipulapy-tpu-ci` service account with exactly
  `roles/tpu.admin`, `roles/compute.viewer`, `roles/iam.serviceAccountUser`;
- creates the `github` Workload Identity pool and the `github-manipulapy` OIDC
  provider, conditioned on repository and ref;
- binds the repository principal to `roles/iam.workloadIdentityUser`;
- creates a 15 USD budget alert.

**Never create or upload a JSON service-account key.** Authentication is OIDC:
`google-github-actions/auth` exchanges the GitHub token for a short-lived
credential at job time. `.gitignore` already excludes `gha-creds-*.json`, and
the artifact upload step excludes it again, specifically so a key file cannot
leak if one is ever produced.

### 2.3 Repository variables

Settings → Secrets and variables → Actions → **Variables**. These are
`vars.*`, not secrets:

| variable | value |
| --- | --- |
| `GCP_PROJECT_ID` | the project id |
| `GCP_WIF_PROVIDER` | `projects/<PROJECT_NUMBER>/locations/global/workloadIdentityPools/github/providers/github-manipulapy` |
| `GCP_TPU_SERVICE_ACCOUNT` | `manipulapy-tpu-ci@<PROJECT_ID>.iam.gserviceaccount.com` |
| `GCP_TPU_ZONE` | `europe-west4-b` |

`GCP_WIF_PROVIDER` uses the project **number**, not the id:

```bash
gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)'
```

Getting this wrong produces an OIDC failure that does not name the cause.

### 2.4 Protected environment

Settings → Environments → **New environment** → `tpu-release`.

- add yourself as a **required reviewer**;
- restrict deployment branches to the release branch you dispatch from
  (`release/v1.5.0` for 1.5.0) and tag pattern `v1.5.*`.

`tpu-release.yml` has no branch or tag trigger. It runs on `workflow_dispatch`
and `workflow_call` only, so the ref the environment checks is the branch
chosen when you dispatch it (or the ref of a workflow that calls it). The
`tpu-contract` job declares `environment: tpu-release`. Without the
environment the job fails immediately.

The TPU VM image (`v2-tpuv5-litepod`) must provide Python 3.12 or newer,
because the `jax-tpu` extra installs nothing below that. Check it once the
quota is granted. The driver the job runs on the VM installs `.[dev,jax-tpu]`
with a plain `pip install`, not from a hash-locked file.

### 2.5 Verify

`tpu-release.yml` supports `workflow_dispatch`, so it can be exercised before a
real release — but `gpu-release-gate` runs first and requires a successful
`gpu-axes-passed` on that exact SHA. **Phase 1 must be working before Phase 2
can be tested at all.** That ordering is deliberate.

On the run, confirm:

- `Testing exact commit <sha>` and `Tested commit: <sha>` both match the target;
- `test_running_on_real_tpu` passed — it asserts every device reports
  `platform == "tpu"`, so a CPU fallback fails rather than quietly passing;
- all four `assert_junit_no_skips.py` calls passed;
- the `tpu-contract-<sha>` artifact downloaded and retained.

Then verify teardown independently. The delete step is `if: always()` and
re-checks with `describe` then `list`, but confirm yourself:

```bash
gcloud compute tpus tpu-vm list \
  --project="$PROJECT_ID" --zone=europe-west4-b \
  --filter="name~'^manipulapy-'"
```

The filtered list must be empty. A leaked TPU VM bills continuously.

---

## Phase 3 — Release sequencing

Order matters and is the most common way this goes wrong:

1. Bring the runner online, set `GPU_RUNNER_ENABLED=true`.
2. Push the tag. Let CI run to completion.
3. **Wait for `gpu-axes-passed` and `tpu-axes-passed` to actually report
   success.**
4. Only then publish the GitHub Release, which triggers `publish.yml`.

Publishing immediately after tagging races the release gates against the GPU and
TPU jobs. A gate looks up a marker that does not exist yet and fails closed.

Keep `GPU_RUNNER_ENABLED=true` through completion. If it flips to `false`
mid-flight the marker becomes `skipped`, which is not evidence.

TPU evidence is part of the gate. With `TPU_RUNNER_ENABLED=true` and the runner
online, **TPU Colab Contract** runs on the push to `main` and again on the tag
([C.6](#c6-trigger-a-run)), so `tpu-axes-passed` lands on the released commit
(the release tag points at main's merge commit). Wait for it in step 3 (about
45 minutes). If Colab failed to assign a TPU, re-run `tpu-colab.yml` on `main`
(`gh workflow run tpu-colab.yml --ref main`) before creating the release. That
run tests the head of `main`, so the head must still be the release commit. Attach
the `tpu-colab-<sha>-<attempt>` log to the GitHub Release: Actions keeps logs
and artifacts for at most 90 days. A failed, skipped or missing Colab run
blocks `publish.yml`.

Anything that blocks publication: missing live GPU evidence or missing live TPU
evidence from the Colab route. The Google Cloud TPU gate would also block on TPU capacity errors, reviewer approval timeout,
CPU fallback, a skipped test, a contract failure, a job timeout, or a teardown
failure, but it is not wired into `publish.yml` today.

---

## Colab TPU runner (required for publishing)

**Status (2026-12-16): the runner stays registered as an accepted risk, and
the job runs only while the repository variable `TPU_RUNNER_ENABLED` is
`true`.** A fork pull request can add a workflow of its own that targets any
self-hosted runner of this public repository. The job's head-repository guard
covers only `tpu-colab.yml` itself, so the fork-workflow approval policy is
what stands between fork code and the runner's Google credential: never
approve a fork run whose pull request changes anything under `.github/`.
[C.7](#c7-run-the-contract-by-hand-fallback) is the fallback when the runner
can't be used.

`tpu-colab.yml` runs `scripts/run_tpu_contract_colab.py` on a Colab TPU v5e
from a second self-hosted runner labelled `colab-tpu`, and reports the
check-run `tpu-axes-passed`. It needs no TPU quota and no GitHub secret: the
colab CLI signs in with Application Default Credentials (ADC) stored on the
runner. The check gates publishing: `publish.yml` calls `tpu-release-gate.yml`,
which requires a successful `tpu-axes-passed` from the GitHub Actions app on the
release SHA. Branch protection must not require it.

The credential carries the `cloud-platform` scope, so choose its account
with care, and keep the runner on its own Linux user:

- **The account.** A dedicated Google account with no Google Cloud projects
  and no billing keeps the scope from reaching anything but Colab, but it
  must be able to get a TPU v5e from Colab. A fresh dedicated account's
  first run here ended in "Allocation request for V5E1 timed out" after
  about 9 minutes; `colab usage` showed 0.00 compute units for it, while the
  owner's account, which gets v5e runtimes, has a positive balance. Whether
  the zero balance alone caused the timeout is not confirmed (a new account
  may also need to open Colab in a browser and accept its terms). Before
  using a dedicated account, open colab.research.google.com with it once
  and give it compute units.
  This repository's runner uses the owner's own account instead (owner
  decision, 2026-12-14), accepting that the credential also reaches the
  owner's Cloud projects; the separate Linux user is then the main guard.
- **Run this runner as its own Linux user.** The GPU runner runs as your
  login user; with a separate user and a `700` home directory, its jobs cannot
  read the credential file. That only holds if your login user cannot become
  root without a password, so don't give it passwordless `sudo`.

### C.1 Create the runner user

```bash
sudo useradd --create-home --shell /bin/bash gha-colab
sudo chmod 700 /home/gha-colab
sudo -iu gha-colab      # every step below until C.5 runs as gha-colab
```

### C.2 Install the colab CLI and the Google Cloud CLI

Neither needs `sudo`. Install them before registering the runner: `config.sh`
records the current `PATH` in `~/actions-runner/.path`, and the service runs
jobs with that `PATH`.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # uv for this user
~/.local/bin/uv tool install google-colab-cli     # checked against 0.8.1

cd ~
curl -O https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz
tar -xf google-cloud-cli-linux-x86_64.tar.gz
./google-cloud-sdk/install.sh                     # say yes to the PATH update
exit
sudo -iu gha-colab                                # log in again for the new PATH
command -v colab gcloud
colab version
```

Skip `gcloud init` and `gcloud auth login`: only the ADC file is needed, and
gcloud is used only to create it.

### C.3 Create the ADC credential

The scope list is the one `colab readme` documents for `--auth adc`:

```bash
gcloud auth application-default login --no-launch-browser \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
chmod 600 ~/.config/gcloud/application_default_credentials.json
```

Open the printed URL in a private browser window, sign in with the account
chosen above, and paste the code back. To switch accounts later, run
`gcloud auth application-default revoke` first, then this login again. To withdraw
the credential later, run `gcloud auth application-default revoke` as this
user.

### C.4 Dry check, then register the runner

Both commands use the credential but allocate no VM:

```bash
colab --auth adc sessions   # expect no sessions
colab --auth adc usage      # compute-unit balance and rate
```

Settings → Actions → Runners → **New self-hosted runner** → Linux x64. Copy
the version, SHA-256 and token that page shows into:

```bash
mkdir ~/actions-runner && cd ~/actions-runner
curl -o actions-runner-linux-x64-<VERSION>.tar.gz -L \
  https://github.com/actions/runner/releases/download/v<VERSION>/actions-runner-linux-x64-<VERSION>.tar.gz
echo "<SHA256>  actions-runner-linux-x64-<VERSION>.tar.gz" | sha256sum -c
tar xzf actions-runner-linux-x64-<VERSION>.tar.gz
./config.sh --url https://github.com/boelnasr/ManipulaPy --token <TOKEN> \
  --name colab-tpu --labels colab-tpu
exit
```

Give this runner only the `colab-tpu` label, never `gpu`, and don't add
`colab-tpu` to the GPU runner. If you install or move a tool after
`config.sh`, run `./env.sh` in `~/actions-runner` again and restart the
service.

### C.5 Install the service (as your admin user)

The home directory is `700`, so enter it through `sudo`. `svc.sh install`
takes the user to run the service as:

```bash
sudo bash -c 'cd /home/gha-colab/actions-runner && ./svc.sh install gha-colab && ./svc.sh start && ./svc.sh status'
```

Settings → Actions → Runners should now list `colab-tpu` as Idle.

### C.6 Trigger a run

First switch the job on: Settings → Secrets and variables → Actions →
**Variables**, `TPU_RUNNER_ENABLED` = `true`, or
`gh variable set TPU_RUNNER_ENABLED --body true`. Set it only while the runner
is online, and back to `false` when it isn't; while it isn't `true` the job is
skipped, as the GPU jobs are without `GPU_RUNNER_ENABLED`. To take the runner
itself offline, stop its service
(`sudo systemctl stop actions.runner.boelnasr-ManipulaPy.colab-tpu.service`).
With the switch on:

- **By hand:** Actions → **TPU Colab Contract** → **Run workflow**, on the
  branch or tag to test, or `gh workflow run tpu-colab.yml --ref <ref>`. The
  run tests that ref's commit. Use it to re-run on `main` when Colab assigned
  no TPU to the push run.
- **On a pull request:** add the `tpu` label (create it once with
  `gh label create tpu`). Each later push to the labelled pull request runs
  again. Only pull requests from this repository qualify.
- **Automatically:** every push to `main` or a `release/**` branch, and every
  `v*.*.*` tag push. A push to `main` costs one Colab TPU run (about 45
  minutes).

A run takes about 35 minutes of TPU v5e time (36.5 minutes at accc7b9 on
2026-12-14, the TPU assignment included) and spends compute units. Look
at the `tpu-colab-<sha>-<attempt>` artifact for the full log; Actions keeps it
for at most 90 days, so attach the release run's log to the GitHub Release.
If the switch is on while the runner is offline, triggered runs wait in the
queue and GitHub drops them after 24 hours. That blocks nothing, because no
gate reads the check.

After a cancelled or timed-out run, check for a leftover VM as `gha-colab`:
`colab --auth adc sessions`, then `colab --auth adc stop --all` if one is
listed. An allocation that timed out after the server assigned a TPU can be
listed with no name, and `stop --all` may not stop it. Then stop it by the
endpoint that `colab --auth adc sessions` lists (`colab stop --help` shows the
option), and run `colab --auth adc sessions` again to confirm it is gone.

A job condition in this repository's workflows does not keep fork code off a
self-hosted runner: a fork pull request can add its own workflow that targets
the runner's labels. The fork pull request workflow approval policy, set to
require approval for all outside collaborators (Settings → Actions →
General), is what does. Never approve a fork run whose pull request changes
anything under `.github/`.

### C.7 Run the contract by hand (fallback)

When the runner can't be used, run the driver yourself as the user that holds
the credential (`gha-colab`, set up in C.1–C.3), on the full SHA of the
reviewed release commit. This gives no GitHub check, so the TPU gate of
`publish.yml` still fails until `tpu-colab.yml` passes on the release commit.
The commands match the workflow's run step. Start from your admin shell: `gha-colab` has no `sudo`, so
if you are still in its shell after C.3, skip the first line.

```bash
sudo -iu gha-colab
SHA=<full 40-character SHA of the reviewed release commit>
git clone --quiet https://github.com/boelnasr/ManipulaPy.git "tpu-$SHA"
cd "tpu-$SHA" && git checkout --quiet "$SHA"
LOG="$HOME/$(date -u +%F)-${SHA:0:7}-v5e.log"
COLAB_CLI_REQUEST_TIMEOUT=1200 COLAB_CLI_PUBLIC_API=1 \
  timeout --signal=INT --kill-after=2m 60m \
  colab --auth adc run --tpu v5e1 --timeout 900 \
  scripts/run_tpu_contract_colab.py "$SHA" 2>&1 | tee "$LOG"
grep -a '^RESULT:' "$LOG" | tail -n 1   # must be RESULT: PASS (...)
grep -a '^Driver:' "$LOG"               # see below
sha256sum scripts/run_tpu_contract_colab.py
```

The log is evidence only if its last `RESULT:` line is `RESULT: PASS` and its
`Driver:` line ties the driver that ran to the tested commit. `colab run`
executes the script without `__file__`, so the driver usually cannot read its
running copy and prints `Driver: running copy not found; sha256 of <clone copy>
is <digest>`. That digest must equal the `sha256sum` above: the local file is
the copy `colab run` executed, and the clone's copy is the one at `$SHA`.
`Driver: identical to ...` is also accepted; `DIFFERS from` is not.
Copy it into `docs/tpu_evidence/` as your login user
(`sudo cp /home/gha-colab/<log> docs/tpu_evidence/`, then `chown` it to
yourself), and commit it on its own.

The released commit cannot be the tested one: the evidence commit and the
merge into `main` each make a new commit. So record, with the release, that
only documentation changed in between:

```bash
SHA=<the same full SHA>   # set in the gha-colab shell, not in this one
git diff --name-only "$SHA" v<VERSION>   # only docs/ files and CHANGELOG.md
```

Anything else in that list means the code changed after the TPU run, and the
run must be repeated on the new commit. After a cancelled or timed-out run,
check for a leftover VM as in C.6.

---

## Cost

`v5litepod-1` runs roughly 1.20–1.40 USD/hour on demand in `europe-west4`. The
`tpu-contract` job caps at `timeout-minutes: 60`, with a 24-minute inner timeout
on the test step and a 7-minute cap on creation, so a worst-case run costs a
little over a dollar.

The 15 USD budget alert from the setup block is a notification threshold, not a
spending cap. It will not stop a leaked VM from billing — the teardown
verification in §2.5 is what protects you.

The self-hosted runner costs nothing beyond the machine's own power.

---

## Troubleshooting

**GPU jobs stay `skipped`.** `GPU_RUNNER_ENABLED` is not exactly `true`, or the
run is a fork PR. The comparison is a string equality against `'true'`.

**Jobs queue forever.** No online runner carries the `gpu` label. Check
Settings → Actions → Runners shows it Idle, not Offline.

**Device assertion fails on a machine with a working GPU.** Almost always a
service-level environment variable — see §1.3.

**`gpu-axes-passed` is green but `gpu-release-gate` fails.** The gate looks up
the marker for `GITHUB_SHA`, the exact release commit. A marker on a different
commit does not count. Confirm the tag points at the SHA that CI ran.

**OIDC authentication fails.** Three usual causes: `GCP_WIF_PROVIDER` uses the
project id instead of the number; the provider's attribute condition does not
match the branch or tag being run; or the principal binding was never applied.

**The attribute condition rejects a ref.** Known limitation. The condition
hardcodes `refs/heads/release/v1.5.0` and tag prefix `refs/tags/v1.5`, so it
must be widened when the next release branch is cut (a 1.6 branch or tag is
rejected until then). The failure presents as a permission error, not as a
stale-condition message.

---

## Checklist

Phase 0

- [ ] TPU v5e quota requested in `europe-west4-b`

Phase 1 — GPU

- [ ] Host verified: driver, `/dev/nvidia*`, torch CUDA, numba CUDA
- [ ] Runner registered with the `gpu` label, installed as a service
- [ ] Service environment free of CPU-forcing variables
- [ ] `GPU_RUNNER_ENABLED=true`
- [ ] `cupy-gpu`, `torch-cuda`, `jax-cuda`, `gpu-axes-passed` all green

Phase 2 — TPU

- [ ] Project created and billing linked
- [ ] `CONTRIBUTING.md` gcloud block run; no JSON key created
- [ ] Four `GCP_*` repository variables set
- [ ] `tpu-release` environment created with a required reviewer
- [ ] `workflow_dispatch` run green, artifact retained, teardown verified empty

Phase 3 — Release

- [ ] Tag pushed, CI green, `gpu-axes-passed` and `tpu-axes-passed` confirmed on the tag SHA
- [ ] Release published from the existing tag
- [ ] TPU teardown verified again after the release run

Colab TPU runner (required for publishing)

- [ ] Account chosen: a dedicated one that has opened Colab once and has compute units, or your own (see above)
- [ ] `gha-colab` user with a `700` home; colab CLI and gcloud installed for it
- [ ] ADC created with the `colab readme` scopes; `colab --auth adc sessions` works
- [ ] Runner registered with only the `colab-tpu` label, installed as a service
- [ ] `TPU_RUNNER_ENABLED=true` while the runner is online, `false` otherwise
- [ ] Release: **TPU Colab Contract** green on `main` and the tag (re-run on `main` if Colab assigned no TPU), its log attached to the GitHub Release
