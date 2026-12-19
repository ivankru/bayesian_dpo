# DPO + SFT coupling pilot

HelpSteer3-Preference, Qwen3-4B-Instruct-2507, AdamW, lr `1e-6`, batch 24, seed 43, 500 optimizer steps.

This entry point is `dpo_sft_steer.py`. It does not go through `train_dpo`, `soft_dpo_steer.py`, or `hard_dpo_steer.py`.

Do not launch these runs with `universal.sh` or `universal_batch.sh`. Those files belong to the existing HelpSteer probes.

The v2 rerun writes to `checkpoints/hsteer/4b/dpo_sft_coupling_v2/`. The historical directory `dpo_sft_coupling/` and the historical `lambda0.json` value `6.7026549053672895` stay untouched.

Seed 43 finished at 500 steps. Seeds 44 and 45 reuse `lambda0_v2.json` from calibration model seed 43. Pass `--calibration-model-seed 43`. Do not recompute lambda0. Diagnostic dots, norms, and cosines accumulate in FP64. Training stays BF16 with FP32 log-probabilities.

Multi-seed launchers:

```bash
DRY_RUN=1 bash /home/jovyan/kruzhilov/universal_batch_dpo_sft_multiseed.sh
# notebook wrappers:
# kruzhilov/universal_batch_dpo_sft_seed44_wave1.sh
# kruzhilov/universal_batch_dpo_sft_seed44_wave2.sh
# kruzhilov/universal_batch_dpo_sft_seed45_wave1.sh
# kruzhilov/universal_batch_dpo_sft_seed45_wave2.sh
```

## Launcher

`/home/jovyan/kruzhilov/universal_batch_dpo_sft_v2.sh`

- One process per GPU. It never forks when `MPI_SIZE>1`.
- Second 4-GPU wave: `POINT_OFFSET=4` or `universal_batch_dpo_sft_v2_wave2.sh`.
- Dry-run: `DRY_RUN=1 bash /home/jovyan/kruzhilov/universal_batch_dpo_sft_v2.sh`
- The launcher reads `lambda0_v2.json`. It does not reuse the historical `lambda0.json`.
- Do not edit a launcher while a job is reading it. Write a new file and `mv`.

The notebook submit is the same pattern as the other batch jobs. SSH cannot submit the job.

## Before training

On a GPU, from `/home/jovyan/kruzhilov/soft_dpo`:

```bash
python3 experiments/dpo_sft_coupling/calibrate_lambda.py --seed 43 --logprob-precision fp32
python3 experiments/dpo_sft_coupling/diagnose_gradients.py --seed 43 --lambda0-json experiments/dpo_sft_coupling/lambda0_v2.json
```

Calibration writes `lambda0_v2.json` and does not step the optimizer. Model initialization uses seed 43. Calibration batches still use seed 12345. Validation subsets still use seed 7.

Recorded training defaults: LoRA r=16, alpha=32, dropout 0.05, targets `q,k,v,o,gate,up,down_proj`, AdamW betas (0.9, 0.999), eps 1e-8, weight decay 0.01, gradient clip 0. Warmup is 25 steps at a 500-step budget. The model stays BF16. Response log-probabilities accumulate in FP32.

## Checkpoints

- `latest/` stores the adapter and `trainer_state.pt`. It does not store `optimizer.pt`.
- `latest/` is rewritten every 50 steps and at the end.
- Adapter snapshots go to `adapters/step_000200`, `step_000300`, and `step_000500`.
- The tokenizer is written once in the run root.
- A finished or interrupted run cannot resume AdamW from `latest/`, because optimizer state is not saved.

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

## Checks

```bash
python3 experiments/dpo_sft_coupling/test_dpo_sft.py
python3 experiments/dpo_sft_coupling/test_dpo_sft_v2.py
python3 experiments/dpo_sft_coupling/test_dpo_sft_v3.py
python3 experiments/dpo_sft_coupling/cosine_precision_table.py
python3 experiments/dpo_sft_coupling/disk_budget.py
python3 dpo_sft_steer.py --help
```

A 3-step smoke, after `lambda0_v2.json` exists:

```bash
python3 dpo_sft_steer.py --loss-mode pure_dpo --beta 0.1 --sft-weight LAMBDA \
  --lambda0-json experiments/dpo_sft_coupling/lambda0_v2.json \
  --max-steps 3 --skip-kl --gradient-diagnostics-interval 0 --max-val-pairs 24 --seed 43 \
  --logprob-precision fp32 --save-every 50 --min-free-disk-gb 8
```

Resume is the same command with `--resume RUN_DIR`. A resume whose `config.json` does not match the current metrics version stops before rewriting results.

KL re-evaluation of an old adapter writes a new JSON and refuses to overwrite an existing file:

```bash
python3 experiments/dpo_sft_coupling/reeval_kl_mc.py \
  --adapter OLD_ADAPTER_DIR --output NEW_KL_JSON
```
