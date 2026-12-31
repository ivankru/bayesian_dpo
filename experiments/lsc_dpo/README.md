# Dynamic DPO vs Dynamic Normalized DPO

Pure DPO on HelpSteer3-Preference and Qwen3-4B-Instruct-2507. Static `pure_dpo` controls with `beta=0.1` for seeds 43-46 already exist under `checkpoints/hsteer/4b/dpo_sft_coupling_v2/` and are not relaunched.

New runs write to `checkpoints/hsteer/4b/lsc_dpo_v1/`.

- Role B: Dynamic DPO, `loss = mean(softplus(-beta_t * delta))`
- Role C: Dynamic Normalized DPO, `loss = (beta0 / beta_t) * (mean(softplus(-beta_t * delta)) - log 2)`
- C reads `beta_t` from the paired B process. It does not run its own controller.

```bash
DRY_RUN=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
bash /home/jovyan/kruzhilov/smoke_lsc_dpo.sh
# notebook: kruzhilov/smoke_lsc_dpo.sh
# smoke writes to checkpoints/hsteer/4b/lsc_dpo_v1_smoke/
bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
RESUME=1 bash /home/jovyan/kruzhilov/universal_batch_lsc_dpo_8gpu.sh
python experiments/lsc_dpo/collect_results.py
```
