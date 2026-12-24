"""One data-parallel optimizer update per batch. State follows last.ckpt."""
import json
from pathlib import Path
import time

import torch
import torch.distributed as dist
from lightning.pytorch import Callback

from budget_math import EPOCHS, train_flops, wit_assets_sha256


class BudgetMetrics(Callback):
    def __init__(self):
        self.total = dict(step=0, rows=0, inputs=0, padded_tokens=0, tokens=0,
                          flops_est=0, gpu_hours=0., train_s=0.)
        self.start = None

    def state_dict(self):
        return dict(self.total)

    def load_state_dict(self, state_dict):
        # Older checkpoints can carry extra diagnostics. Restore only the counters we use.
        self.total = {key: state_dict[key] for key in self.total}

    def on_train_start(self, trainer, pl_module):
        assert trainer.accumulate_grad_batches == 1
        assert self.total["step"] == trainer.global_step, "Missing or stale budget state"
        m = getattr(pl_module, "model", None)
        self.backbone = m.backbone if m is not None else pl_module.backbone
        self.arm = ("N" if self.backbone.causal else
                    "G" if pl_module.hparams["caption_views"] else "B")
        cfg = self.backbone.bert.config
        self.shape = dict(width=cfg.hidden_size, intermediate=cfg.intermediate_size,
                          layers=cfg.num_hidden_layers)
        if self.arm == "N":
            self.shape["vocab"] = cfg.vocab_size
        else:
            parts = [x for x in m.projector.modules() if isinstance(x, torch.nn.Linear)]
            self.shape["projector"] = sum(x.in_features * x.out_features for x in parts)
            self.shape["slices"] = parts[-1].out_features * m.sigreg.num_slices
        self.device = pl_module.device
        self.output = Path(trainer.default_root_dir)
        self.world = trainer.world_size
        self.seed = int(pl_module.hparams["seed"])
        self.wit_assets_sha256 = wit_assets_sha256()
        if trainer.is_global_zero:
            from wit_metrics import Wit
            self.wit = Wit(self.device)
            if not self.wit.ok:
                raise RuntimeError("WIT baseline outside tolerance")
            self.write("budget", dict(resume_step=trainer.global_step, shape=self.shape,
                                      world=self.world, reference=self.wit.baseline,
                                      reference_ok=self.wit.ok, wit_assets_sha256=self.wit_assets_sha256))
        trainer.strategy.barrier()
        save = trainer.save_checkpoint

        def pause_save(*args, **kwargs):
            try:
                return save(*args, **kwargs)
            finally:
                self.start = time.perf_counter()

        trainer.save_checkpoint = pause_save
        # Lightning may skip the epoch-start hook for a mid-epoch restart.
        self.start = time.perf_counter()

    def write(self, name, values):
        entry = dict(method=self.arm, seed=self.seed, **values)
        with (self.output / (name + ".jsonl")).open("a") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")

    def on_train_epoch_start(self, trainer, pl_module):
        trainer.strategy.barrier()
        self.start = time.perf_counter()

    def on_validation_end(self, trainer, pl_module):
        self.start = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        assert step == self.total["step"] + 1
        views = [v[pl_module.key] for v in batch.get("views", [batch])]
        rows, length = views[0].shape
        assert all(v.shape == (rows, length) for v in views)
        inputs = rows * len(views)
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - self.start
        # Counts in a single local batch fit exactly in float64. Accumulate as integers.
        local = torch.tensor([[elapsed, rows, inputs, inputs*length, 0]],
                             device=self.device, dtype=torch.float64)
        local[0, 4] = sum(v.ne(self.backbone.pad_id).sum() for v in views)
        if self.world > 1:
            records = torch.empty((self.world, local.size(1)), device=self.device, dtype=local.dtype)
            dist.all_gather_into_tensor(records, local)
        else:
            records = local
        durations, *counts = zip(*records.tolist())
        elapsed = max(durations)
        rows, inputs, padded, valid = (int(sum(col)) for col in counts)
        assert 0 < valid <= padded
        t = self.total
        t["step"] = step
        t["rows"] += rows
        t["inputs"] += inputs
        t["tokens"] += valid
        t["padded_tokens"] += padded
        t["flops_est"] += inputs * train_flops(length=length, **self.shape)
        t["train_s"] += elapsed
        t["gpu_hours"] = t["train_s"] * self.world / 3600
        end = bool(trainer.is_last_batch)
        epoch = trainer.current_epoch + 1
        final = (end and epoch == trainer.max_epochs) or step == trainer.max_steps
        interval = 100
        full = final or step % interval == 0 or (end and epoch in EPOCHS)
        check = full or step % 50 == 0
        extra = {}
        if check:
            trainer.strategy.barrier()
            if trainer.is_global_zero:
                extra, draws = self.wit.measure(self.backbone, full, full)
                torch.cuda.synchronize(self.device)
            trainer.strategy.barrier()
            if trainer.is_global_zero and full:
                self.write("wit", dict(step=step, epoch=epoch, wit_assets_sha256=self.wit_assets_sha256,
                                       draws=draws, **extra))
        if trainer.is_global_zero and (step % 10 == 0 or step == 1 or end or final):
            # Keep elapsed seconds in the resume state. Publish cumulative GPU hours.
            costs = {k: v for k, v in t.items() if k != "train_s"}
            self.write("budget", dict(**costs, epoch=epoch, epoch_end=end, final=final,
                                      paired_wit=full, views=len(views), length=length, **extra))
            metrics = {"budget/" + k: v for k, v in costs.items()}
            for logger in trainer.loggers:
                logger.log_metrics({**metrics, **extra}, step=step-1)
        self.start = time.perf_counter()
