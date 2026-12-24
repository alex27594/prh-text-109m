# prh-text-109m · Three 109M text encoders

We trained three BERT-base encoders from scratch on the same caption pool. **G** samples a caption independently for each view. **B** makes all views from a single caption. **N** predicts the next token. This is an independent retraining of [Balestriero and LeCun](https://arxiv.org/abs/2610.39302), using [their training code](https://github.com/galilai-group/prh-proof/tree/5f660895d370083eeecb6a8da86407835cf50ceb).

Hugging Face checkpoints · [G](https://huggingface.co/makoomaky/prh-text-109m-g) · [N](https://huggingface.co/makoomaky/prh-text-109m-n) · [B](https://huggingface.co/makoomaky/prh-text-109m-b)

## Results

WIT-1024 mutual 10-NN measures how often a caption and its paired image share neighbors in their respective embedding spaces. Higher is better. G scored highest both after 899.85 million row presentations and at a shared cost of 217.6 H100 hours. Each method was trained once with seed 1.

| Comparison | G | N | B |
|---|---:|---:|---:|
| 10.0M row presentations | .08525 | .05752 | .04570 |
| 20.0M | .11436 | .06826 | .06084 |
| 30.0M | .12900 | .07646 | .06572 |
| 899.85M, final | **.17725** | .11191 | .08633 |
| 108.8 H100 hours | .15928 | .11084 | .08047 |
| 217.6 H100 hours | **.17236** | .11191 | .08408 |
| Final, last layers only | .16133 | .10586 | .07354 |
| Final, maximum linear CKA | .50090 | .34517 | .29385 |

At 217.6 H100 hours the G − N difference is .0604. The approximate paired 95% interval is .0473 to .0736, conditional on the selected layers and this seed. The methods process different numbers of sequences per row. See [measurement protocol and costs](METHODS.md).

![WIT alignment by row presentations and training GPU hours](results/curves.png)

Thin lines connect logged measurements. Dots mark the nine common epoch snapshots. At the shared cost limit, G and B were measured between saved epochs. [Logged steps and saved epochs](results/comparison.json) are listed separately.

Excluding 43 WIT pairs with matching captions or prefixes in the training pool leaves the ranking unchanged. On the remaining 981 pairs, G scores .17849, N .11050 and B .08634.

## Sentence similarity

Spearman correlation on STS-B test without fine-tuning. Pooling changes G's score by .055.

| Method | Native pooling | Masked mean |
|---|---:|---:|
| G | .6394 | .5848 |
| N | .4866 | .4866 |
| B | .4653 | .4037 |
| Pretrained BERT-base | .5514 | .5514 |

## Run on CPU

Use Python 3.11 in an isolated environment. If you already have the local G folder, skip the download.

```sh
python -m pip install -r requirements.txt
python download.py makoomaky/prh-text-109m-g G models/G
python encode.py models/G "A dog running." "A boat at dusk."
python encode.py models/G "A dog running." "A boat at dusk." --mean --out mean.npy
python check.py models/G G
```

The output is an FP32 array of shape `[number of texts, 768]`. Native pooling uses CLS for G and B, masked mean for N. The `--mean` flag uses masked mean for all three. The maximum length is 64 tokens including CLS and SEP. N uses causal attention. The exports contain no pooler, prediction head or optimizer state.

## Reproduce the evaluation

```sh
python evaluate.py models/G --expected .17725 --overlap results/overlap.json
python download.py makoomaky/prh-text-109m-n N models/N
python evaluate.py models/N --expected .11191 --overlap results/overlap.json
python download.py makoomaky/prh-text-109m-b B models/B
python evaluate.py models/B --expected .08633 --overlap results/overlap.json
python evaluate.py --expected .11143
```

The first call downloads 1.33 GB of [pinned evaluation assets](assets.json) and builds a local cache of 12 DINOv2 image layers. The loader decodes one image at a time and batches eight transformed images. Each model snapshot adds 436 MB. Reuse the cache with `--offline`. The last command runs pretrained BERT-base. With four CPU threads on macOS and local assets, it took 472 seconds on a cold cache (peak RSS 1,607 MiB) and 37 seconds on a warm cache. Each trained encoder took about 30 seconds with cached image features, before overlap filtering. A difference above .003 in WIT mutual 10-NN fails the check. [CPU results](results/cpu.json) include STS-B and the WIT overlap analysis.

For an early checkpoint, the loader uses the same root configuration and tokenizer.

```sh
python download.py makoomaky/prh-text-109m-g G models/G --epoch 1
python evaluate.py models/G --epoch 1 --expected .08525
```

## Files

- [Weights and SHA-256](results/weights.json) for epochs 1, 2, 3, 5, 10, 25, 50, 75 and 90, plus G24, G49 and N44.
- [Training recipes and export](training/README.md) with the [corpus manifest](manifest.json).
- [Recorded costs and scores](results/trajectory.csv). Run `python compare.py` to regenerate the figure and [paired comparisons](results/comparison.json).
- [Attribution and source licenses](NOTICE). The code is licensed under [MIT](LICENSE). The encoder weights and tokenizer use Apache 2.0.

## Author

**Alexander Sukhochev** · [ORCID](https://orcid.org/0009-0009-5254-3465) · [OpenReview](https://openreview.net/profile?id=%7EAlexander_Sukhochev1) · [LinkedIn](https://www.linkedin.com/in/alexander-sukhochev-46a74a154/)
