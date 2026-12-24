# Training

The three recipes use the same 4,627 Parquet shards, vocabulary, seed and row sampler. An epoch draws 4,882 global batches of 2,048 rows. It samples part of the pool. A row can reappear in another epoch.

| Arm | Inputs from one row | Loss |
|---|---|---|
| G | Each view samples from the available captions with replacement | View agreement and SIGReg, λ = 0.01 |
| B | All views use the same sampled caption | Same as G |
| N | One sampled caption, causal attention | Next-token cross-entropy |

G and B use two global and six local views per row. The retained fractions are 0.5–1 and 0.15–0.5 respectively, with a masking rate of 0.15. SIGReg runs locally on each rank. All arms use 64 positions, mixed BF16, AdamW (β₁ 0.9, β₂ 0.999, weight decay 0.05), gradient clipping at 1.0 and a peak learning rate of 0.0002. The first 5% of updates warm up from 1% of peak. Cosine decay ends at 0.1% of peak.

## Environment

Run from the code repository root in a separate Linux x86-64 environment with Python 3.11.18 and CUDA 12.8. The training environment differs from the CPU evaluation environment. Budget for eight H100 GPUs on one machine, about 2 TiB of host memory and 527 GB for the corpus alone.

```sh
git clone https://github.com/galilai-group/prh-proof.git
git -C prh-proof checkout 5f660895d370083eeecb6a8da86407835cf50ceb
python -m pip install --no-deps -r training/requirements.txt
python -m pip install --no-deps 'git+https://github.com/galilai-group/stable-pretraining.git@ab836bf699a2be712dfcf980a5eb70d36391e876'
python -m pip check
export PRH_RECAP="$PWD/recap"
export EVAL_ASSETS="$PWD/assets"
export PRH_FLICKR="$EVAL_ASSETS/flickr"
python fetch.py "$PRH_RECAP" --corpus
python fetch.py "$EVAL_ASSETS"
python training/prepare.py "$EVAL_ASSETS"
```

The reference encoder looks up its configuration under `bert-base-uncased`.
`prepare.py` links that name to `$EVAL_ASSETS/bert` in the repository root.
Each launch checks the configuration and tokenizer against `assets.json` and
sets `PRH_TOKENIZER` to the same directory before importing the trainer.
The encoder still starts from random weights.

Launch one process per GPU from the same directory and use a separate output directory for each arm.

```sh
torchrun --standalone --nproc-per-node=8 training/train.py G prh-proof runs/G
```

Substitute B or N in both positions. To resume, append `--resume` with the path to that run's trusted full checkpoint. The wrapper commits the sampler cursor after each optimizer step. It restores the cursor before accepting prefetched batches. A new full checkpoint is requested every 1,000 updates. Per-epoch files retain the model weights.

## Export and upstream checks

Use only your own trusted training checkpoints. The reference loader uses pickle. The following commands export the encoder, then create a local evaluation-only wrapper for the upstream CLI.

```sh
python training/export.py prh-proof G "$CHECKPOINT" models/G --tokenizer "$EVAL_ASSETS/bert"
python training/export.py prh-proof G adapter.ckpt models/G --to-upstream
mkdir -p local_eval
cp "$EVAL_ASSETS/stsb/data/test-00000-of-00001.parquet" local_eval/stsb_test.parquet
PRH_TOKENIZER="$EVAL_ASSETS/bert" PRH_COCO="$PWD/local_eval" python prh-proof/evaluate.py sts "$PWD/adapter.ckpt"
```

If you downloaded the published encoder into `models/G`, skip the first command. The adapter contains only encoder tensors. It cannot resume training.

## Differences from the reference runs

The source revision and objective settings follow the reference recipe. Our wrapper seeds before model construction, assigns every eighth file to one rank and samples rank-local permutations. View randomness depends on seed, rank, epoch and row. CUDA dropout is seeded by optimizer step and rank. The same code is used for G, B and N. G resumed from update 1,000. Repeated updates count only toward the total cost.

We have not repeated the full training run with the portable launcher. Timing and floating-point results may vary across machines.
