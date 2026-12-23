# MiniPLE — Language Model Training Optimization
📄 [Technical Report](docs/MiniPLE_Technical_Report.pdf)

**Track B · Token efficiency** · [Analysis notebook](analysis/experiment_1.ipynb) · [Training curves](analysis/figures/full_comparison.pdf) · [Checkpoint verification](analysis/data/muon_1e3_full/confirmation.json) 

We trained MiniPLE, a **146.5M-parameter Transformer**, from scratch on one NVIDIA RTX 3090 (24 GB). We tested whether increasing the Muon optimizer's peak learning rate would let the model match the reference validation loss with fewer training tokens.

After we raised the peak learning rate from `8e-4` to `1e-3`, the first scheduled validation below the target came at **step 18,250**. At that point, **9,830,400 tokens (0.328%)** remained in the reference budget.

| Checkpoint | Optimizer step | Training tokens | Validation loss ↓ | Perplexity ↓ |
|---|---:|---:|---:|---:|
| [Supplied 3B baseline](baselines/3b/) | 18,310 | 2,999,910,400 | 3.008244 | 20.2518 |
| [First qualifying checkpoint](analysis/data/muon_1e3_full/confirmation.json) | **18,250** | **2,990,080,000** | **3.005558** | **20.1975** |
| [Final checkpoint](analysis/data/muon_1e3_full/metrics.jsonl) | 18,310 | 2,999,910,400 | 3.005199 | 20.1902 |

We continued for the final 60 updates to compare the two checkpoints. The 0.328% applies to tokens needed to reach the target. The two other pilots each consumed an additional 204.8 million tokens.

## What we changed

We evaluated loss every 250 updates, but the trainer saved regular checkpoints every 1,000. At step 18,250, the log alone would have given us a score without the model needed to verify it.

- [`train.py`](train.py) saves the first qualifying checkpoint before the final step as `target_first.pt` and logs the step, token count and loss. Training continues without overwriting that checkpoint.
- [`scripts/train.sh`](scripts/train.sh) exposes `MUON_LR` and `MAX_STEPS`. We could pause each pilot at the same update without shortening the learning rate schedule, then resume the selected run with its model, optimizer and data loader state.
- The [analysis notebook](analysis/experiment_1.ipynb) ranks the pilots, plots validation loss against tokens and compares benchmark scores with the supplied baseline.

[View the code changes](analysis/data/experiment_1_code.patch) · [Inspect the training log](analysis/data/muon_1e3_full/train.log)

## Selecting the learning rate

Each pilot ran for 1,250 updates, or 204.8 million predicted tokens. We varied only the Muon peak learning rate. The architecture, AdamW peak learning rate (`6e-4`), seed (`1337`), data order, mixture, batch size and schedule stayed fixed.

| Muon peak learning rate | Validation loss at step 250 | Validation loss at step 1,250 |
|---|---:|---:|
| [8e-4 · reference setting](analysis/data/pilot_muon_8e4_france/metrics.jsonl) | 5.43698 | 3.76405 |
| [9e-4](analysis/data/pilot_muon_9e4_retry/metrics.jsonl) | 5.36659 | 3.75183 |
| [1e-3 · selected](analysis/data/pilot_muon_1e3/metrics.jsonl) | **5.31611** | **3.74073** |

The `1e-3` run had the lowest loss at [all five pilot evaluations](analysis/figures/pilot_comparison.pdf). Its lead over `8e-4` narrowed from 0.121 to 0.023. We resumed that pilot at step 1,250 and counted its tokens once.

## How we verified the result

Track B counts predicted tokens up to the first scheduled validation with full-vocabulary cross-entropy **≤ 3.0082439556717873** on the fixed L2 validation set. **3B** refers to the training token budget. MiniPLE has 18 layers and 146,496,016 trainable parameters.

- **Data parity.** We [verified the SHA-256 hashes](analysis/data/muon_1e3_full/data_hash_check.txt) of the four training streams, tokenizer and validation file against the [reference manifest](baselines/3b/data.sha256).
- **Evaluation schedule.** Each update processed 20 sequences × 2,048 tokens × 4 accumulation steps, or 163,840 tokens. We validated every 250 updates and at the final step. Loss was 3.009783 at step 18,000 and 3.005558 at step 18,250. We used the [first observed crossing](analysis/figures/target_achievement.pdf) without interpolation.
- **Confirmation.** We reloaded the checkpoint with the [reference evaluator](scripts/evaluate_loss.py) and reproduced the loss on 128 sequences of 2,048 tokens each. We used batch size 20, PyTorch 2.8.0, CUDA 12.8, BF16, FlashAttention and Liger.

## What changed in the last 9.83 million tokens?

We ran the full zero-shot suite on both checkpoints with no sample limit. The table shows percentages using the primary metric for each task. The linked JSON files include both raw and normalized accuracy.

| Benchmark | Metric | [Baseline](baselines/3b/evaluation.json) | [Step 18,250](analysis/data/muon_1e3_full/evaluation_target.json) | [Step 18,310](analysis/data/muon_1e3_full/evaluation_final.json) |
|---|---|---:|---:|---:|
| HellaSwag | `acc_norm` | 32.60 | 32.70 | 32.74 |
| PIQA | `acc` | 64.85 | 65.07 | 65.07 |
| ARC-Easy | `acc` | 54.63 | 53.54 | 53.41 |
| ARC-Challenge | `acc_norm` | 26.37 | 25.68 | 25.85 |

The largest change between our checkpoints was **0.17 percentage points** on ARC-Challenge. Both checkpoints scored slightly above the baseline on HellaSwag and PIQA and below it on both ARC tasks.

**Limitations.** We used one random seed and trained only the selected configuration to the full budget. These development-set results leave open whether the advantage repeats across seeds or translates into lower GPU time or cost.

## Reproduce the experiment

You can inspect the [recorded runs](analysis/data/) and [plots](analysis/figures/) without a GPU. To train, clone this repository and run the commands below from its root on Linux x86-64 with Python 3.12 and a CUDA GPU. Use a fresh output directory for each run.

<details>
<summary><strong>1. Install dependencies and verify the data</strong></summary>

The [setup guide](docs/SETUP.md) covers installation and data preparation. The training corpus is reconstructed locally. Training starts from random weights and requires no downloaded checkpoint.

```bash
bash scripts/install.sh
source .venv/bin/activate
python scripts/verify_artifacts.py --checkpoints none
python -m unittest discover -s tests -v
python -u prepare_data.py --out-dir data/ultrafineweb_3b
python train.py --data-dir data/ultrafineweb_3b --validate-data-only
(cd data/ultrafineweb_3b && sha256sum --check ../../baselines/3b/data.sha256)
```

Check that all six files match before using the supplied baseline. If the training data differ, run an unchanged control on the same corpus as the candidate.

</details>

<details>
<summary><strong>2. Run the three pilots and resume the selected checkpoint</strong></summary>

```bash
GPU_ID=0 MUON_LR=8e-4 MAX_STEPS=1250 OUT_DIR=runs/pilot_muon_8e4 bash scripts/train.sh
GPU_ID=0 MUON_LR=9e-4 MAX_STEPS=1250 OUT_DIR=runs/pilot_muon_9e4 bash scripts/train.sh
GPU_ID=0 MUON_LR=1e-3 MAX_STEPS=1250 OUT_DIR=runs/pilot_muon_1e3 bash scripts/train.sh
```

To reproduce our selection, resume the `1e-3` pilot with the step cap removed.

```bash
GPU_ID=0 MUON_LR=1e-3 OUT_DIR=runs/muon_1e3_full \
  bash scripts/train.sh --resume runs/pilot_muon_1e3/pilot_final.pt
```

The trainer writes metrics to `metrics.jsonl` and saves the final model as `final_l3_mix.pt`. If no scheduled validation qualifies before the final step, there is no `target_first.pt` to confirm.

</details>

<details>
<summary><strong>3. Confirm the target and run the benchmarks</strong></summary>

For a run that produced both checkpoints, use the fixed validation inputs and run the full suite without `--limit`.

```bash
run=runs/muon_1e3_full
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_loss.py \
  --checkpoint "$run/target_first.pt" --data-dir baselines/validation \
  --batch-size 20 --device cuda --dtype bf16 --out "$run/confirmation.json"

python -m pip install -r requirements-eval.txt
CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
  --checkpoint "$run/target_first.pt" --data-dir baselines/validation \
  --batch-size 8 --out "$run/evaluation_target.json"

CUDA_VISIBLE_DEVICES=0 python scripts/evaluate.py \
  --checkpoint "$run/final_l3_mix.pt" --data-dir baselines/validation \
  --batch-size 8 --out "$run/evaluation_final.json"
```

[Recorded benchmark environment](analysis/data/muon_1e3_full/benchmark_environment.txt) · [Evaluation protocol](docs/PROTOCOL.md)

</details>

<details>
<summary><strong>Optional · Verify the supplied 3B reference checkpoint</strong></summary>

The [distribution guide](docs/DISTRIBUTION.md) explains how the downloader uses [distribution.json](distribution.json) to locate and verify the release assets. Load only trusted checkpoints.

```bash
python scripts/download_checkpoints.py --checkpoint 3b
python scripts/verify_artifacts.py --checkpoints 3b
```

![Reference training and validation curves for the 3B-token baseline](baselines/3b/losses.png)

The training objective uses sampled softmax during part of the run. Compare models using the full-vocabulary validation loss.

</details>

## Credits and documentation

**Experiment and analysis** by Emanuele Storci and Gianluca Aloisi.

The [original MiniPLE repository](https://github.com/spindro/miniple-challenge) supplies the model, training code, tokenizer, validation set and reference results. To inspect the unmodified [v1.1.0 release](https://github.com/spindro/miniple-challenge/releases/tag/v1.1.0), run `python3 scripts/check_starter.py` in a clean checkout of that release.

[Baseline](docs/BASELINE.md) · [Code guide](docs/CODE_GUIDE.md) · [Reading guide](docs/READING.md) · [Repository instructions](AGENTS.md)
