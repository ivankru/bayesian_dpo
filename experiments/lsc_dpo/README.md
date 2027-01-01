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

`collect_results.py` rejects missing CSVs, duplicate steps, unfinished pairs, mismatched beta/LR/batch hashes, incompatible configs, and incomplete full validation. `--monitor` prints unfinished runs and marks them as such.
