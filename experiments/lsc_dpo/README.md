# Dynamic DPO vs Dynamic Normalized DPO

Pure DPO on HelpSteer3-Preference and Qwen3-4B-Instruct-2507. Static `pure_dpo` controls with `beta=0.1` for seeds 43-46 already exist under `checkpoints/hsteer/4b/dpo_sft_coupling_v2/` and are not relaunched.

New runs write to `checkpoints/hsteer/4b/lsc_dpo_v1/`.

- Role B: Dynamic DPO, `loss = mean(softplus(-beta_t * delta))`
- Role C: Dynamic Normalized DPO, `loss = (beta0 / beta_t) * (mean(softplus(-beta_t * delta)) - log 2)`
- C reads `beta_t` from the paired B process. It does not run its own controller.
- `experiment_id` stays stable. Every launch, including resume, gets a new `attempt_id`.
- Pair messages live under `pair_seed_<seed>/attempts/<attempt_id>/`.

Main launch keeps `beta0=0.1`, `tau_start=0.45`, `z_target=0.4`, `gain=0.1`, batch 24, LR `1e-6`, 500 steps.

```bash
# local dry-run, optional project-root override
DRY_RUN=1 LSC_REPO_ROOT=/home/jovyan/kruzhilov bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh

# inactive 3-step smoke; writes to lsc_dpo_v1_smoke/<attempt_id>/
bash /home/jovyan/kruzhilov/smoke_lsc_dpo.sh
# notebook: kruzhilov/smoke_lsc_dpo.sh

# forced-activation smoke, tau_start=0.5; first beta on zero delta is 0.1*exp(0.04)
bash /home/jovyan/kruzhilov/smoke_lsc_dpo_active.sh
# notebook: kruzhilov/smoke_lsc_dpo_active.sh

# two 4-GPU waves; notebook cannot pass POINT_OFFSET
# wave A: seeds 43-44; wave B: seeds 45-46
bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_wave4a.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_wave4b.sh
# notebook: kruzhilov/universal_batch_lsc_dpo_wave4a.sh
# notebook: kruzhilov/universal_batch_lsc_dpo_wave4b.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_wave4a_resume.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_wave4b_resume.sh

# full 8-GPU launch
bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
RESUME=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh

# Notebook MPI jobs share attempt_id from the lm-mpi-job hostname UUID.
# SLURM_JOB_ID, PBS_JOBID, or PMIX_NAMESPACE are used when present.
# Override with ATTEMPT_ID=attempt_manual_1
# The two 4-GPU waves are independent jobs, so each wave gets its own attempt_id.

python experiments/lsc_dpo/collect_results.py
python experiments/lsc_dpo/collect_results.py --monitor
```

The previous successful smoke remains in `checkpoints/hsteer/4b/lsc_dpo_v1_smoke/hsteer_4b_batch24_lr1e6_*_seed_43`. New smokes use a fresh attempt directory so a repeated test actually runs.

`collect_results.py` rejects missing CSVs, duplicate steps, unfinished pairs, mismatched beta/LR/batch hashes, incompatible configs, and incomplete full validation. `--monitor` prints unfinished runs and marks them as such. `--diagnostic` prints a marked report that still lists every finite pre-activation difference, including values above the old tolerance.

# Scale-only A/D and A/A diagnostics

New A and D runs write to `checkpoints/hsteer/4b/lsc_scale_ad_v1/<experiment_id>/seed_<seed>/<worker>/`. Historical A, B, and C trees stay read-only.

- Role A: `L(beta0)` with `beta0=0.1`
- Role D: `(beta_replay[t]/beta0) * L(beta0)`. `beta0` stays inside softplus. The scale is detached and applied to the loss before backward.
- A and D read one frozen B schedule. They do not run a live controller.
- Combat A/D uses `--determinism-mode legacy`. Strict mode is a separate protocol and a separate `experiment_id`.
- A/A uses workers `A0` and `A1`. Only `A0` writes pair confirmation.

If A/A hashes diverge, find the first differing step and stage. Do not raise the match tolerance.

```bash
# A/A legacy, then strict only if legacy diverges
bash /home/jovyan/kruzhilov/smoke_lsc_scale_aa_legacy.sh
bash /home/jovyan/kruzhilov/smoke_lsc_scale_aa_strict.sh

# short A/D smoke with a local synthetic scale, then combat A/D
bash /home/jovyan/kruzhilov/smoke_lsc_scale_ad.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_scale_ad_wave4a.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_scale_ad_wave4b.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_scale_ad_8gpu.sh

python experiments/lsc_dpo/collect_scale_ad.py
python experiments/lsc_dpo/collect_results.py --diagnostic
```

Dry-run: `DRY_RUN=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_scale_ad_8gpu.sh`.
A/D smoke keeps `--max-steps 500` and `--stop-after-steps 4`, so warmup stays on the 500-step horizon. Scale becomes 3 at step 3, where the learning rate is already nonzero.

# A/B/C/D dynamic beta, protocol `lsc_abcd_strict_v1`

Four independent models share initialization, batches, LR, AdamW, dropout, and one live beta sequence from role B. They do not share weights, gradients, moments, or optimizer state.

- A: `L(beta0)`
- B: `L(beta_t)` and the only live `LSCController`
- C: `(beta0/beta_t) * (L(beta_t) - log 2)`
- D: `(beta_t/beta0) * L(beta0)` with `beta0` always inside softplus

Main runs use strict determinism, `tau_start=0.45`, and no historical replay CSV. Results go to `checkpoints/hsteer/4b/lsc_abcd_strict_v1/<experiment_id>/seed_<seed>/{A,B,C,D,ipc,confirmed.json}`. Smoke trees stay separate. Old `lsc_dpo_v1`, `lsc_scale_ad_v1`, and `dpo_sft_coupling_v2` directories are not rewritten.

```bash
# notebook scripts, no required arguments
bash /home/jovyan/kruzhilov/smoke_lsc_abcd_strict.sh
bash /home/jovyan/kruzhilov/smoke_lsc_abcd_online_strict.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave1.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave2.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave1_resume.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave2_resume.sh
# two independent 4-GPU jobs, one full A/B/C/D quartet each
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave1_seed43.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave1_seed44.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave2_seed45.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave2_seed46.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave1_seed43_resume.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave1_seed44_resume.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave2_seed45_resume.sh
bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave2_seed46_resume.sh

DRY_RUN=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_abcd_wave1.sh
python experiments/lsc_dpo/collect_abcd.py --root checkpoints/hsteer/4b/lsc_abcd_strict_v1/lsc_abcd_strict_v1 --experiment-id lsc_abcd_strict_v1
python experiments/lsc_dpo/collect_abcd.py --root checkpoints/hsteer/4b/lsc_abcd_strict_v1/lsc_abcd_strict_v1 --experiment-id lsc_abcd_strict_v1 --seeds 43,44 --allow-partial-wave
```
