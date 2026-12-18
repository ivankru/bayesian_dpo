# DPO + SFT coupling pilot

HelpSteer3-Preference, Qwen3-4B-Instruct-2507, AdamW, lr `1e-6`, batch 24, seed 43, 500 optimizer steps.

This entry point is `dpo_sft_steer.py`. It does not go through `train_dpo`, `soft_dpo_steer.py`, or `hard_dpo_steer.py`.

Do not launch these runs with `universal.sh` or `universal_batch.sh`. Those files belong to the existing HelpSteer probes. `universal.sh` only starts soft-DPO or SimPO. On 2026-12-07 a running job died because `universal.sh` was rewritten while bash was still reading it (`unexpected EOF`); mpirun then sent SIGTERM to the other ranks. A new file is used so that job never has this script open.

## Launcher

`/home/jovyan/kruzhilov/universal_batch_dpo_sft.sh`

- One process per GPU. It never forks when `MPI_SIZE>1` (that double-launch is what makes mpirun kill the job).
- One process and 8 visible GPUs: local fork, one run per card.
- Two 4-GPU jobs: the second one is `POINT_OFFSET=4 bash universal_batch_dpo_sft.sh`.
- Do not edit the script while a job is running. Replace it by writing a new file and `mv` over the path.

The notebook submit is the same pattern as the other batch jobs: script `kruzhilov/universal_batch_dpo_sft.sh`, one task per GPU. SSH cannot submit the job.

## Before training

On a GPU, from `/home/jovyan/kruzhilov/soft_dpo`:

```bash
python3 experiments/dpo_sft_coupling/calibrate_lambda.py
python3 experiments/dpo_sft_coupling/diagnose_gradients.py
```

Calibration writes `lambda0.json` and does not step the optimizer. The launcher refuses to start without that file. The same `fixed_split.json` is reused by every run; its seed is not the training seed.

Recorded training defaults, taken from the current code rather than retuned: LoRA r=16, alpha=32, dropout 0.05, targets `q,k,v,o,gate,up,down_proj`, AdamW betas (0.9, 0.999), eps 1e-8, weight decay 0.01, gradient clip 0. Warmup is `max(10, steps//20)` = 25 steps at a 500-step budget. The first optimizer step uses lr 0, same as `LambdaLR` in `train_dpo`.

## Points

| GPU | mode | beta |
|---|---|---|
| 0 | standard_sft | 0.01 |
| 1 | normalized_sft | 0.01 |
| 2 | standard_sft | 0.5 |
| 3 | normalized_sft | 0.5 |
| 4 | corrected_sft | 0.01 |
| 5 | corrected_sft | 0.5 |
| 6 | standard_sft | 0.1 |
| 7 | pure_sft | metrics only at 0.1 |

At beta 0.1 the three SFT couplings have the same gradient, so only `standard_sft` is trained there.

## Checks

```bash
python3 experiments/dpo_sft_coupling/test_dpo_sft.py
python3 dpo_sft_steer.py --help
```

A 3-step smoke, after `lambda0.json` exists:

```bash
python3 dpo_sft_steer.py --loss-mode pure_dpo --beta 0.1 --sft-weight LAMBDA \
  --max-steps 3 --skip-kl --gradient-diagnostics-interval 0 --max-val-pairs 24 --seed 43
```

Resume is the same command. `latest/trainer_state.pt` restores the LoRA weights, Adam moments, and RNG. It does not use the old 50-step rewarmup.
