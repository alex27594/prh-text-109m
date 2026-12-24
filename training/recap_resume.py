"""Reproducible sampling from disjoint file shards, independent of worker prefetch."""
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from lightning.pytorch import Callback


def check_pool(args, shard):
    rank, world = shard
    if (not args.shard_data or world != args.devices * args.nodes or world != 8
            or not 0 <= rank < world
            or int(os.environ.get("RANK", rank)) != rank or int(os.environ.get("WORLD_SIZE", world)) != world):
        raise RuntimeError("Expected eight matching launcher and DDP ranks before data loading")
    count = int(args.data.split(":")[1])
    manifest = Path(__file__).resolve().parents[1] / "manifest.json"
    source = json.loads(manifest.read_text())
    if source["revision"] != "457c44d98651bcfdfb3cc8695f5e60a0d2705e78" or not world <= count <= len(source["files"]) == 4627:
        raise ValueError("Unrecognised pool")
    root = Path(os.environ["PRH_RECAP"])
    expected = source["files"][:count]
    files = sorted((root/"data/train_data").glob("train-*.parquet"))[:count]
    if files != [root / item["path"] for item in expected]:
        raise RuntimeError(f"Missing or reordered training shards ({len(files)}/{count})")
    for i in range(rank, count, world):
        if files[i].stat().st_size != expected[i]["bytes"]:
            raise RuntimeError(f"Wrong size for training file {i}")
    return files[rank::world], hashlib.sha256(json.dumps(expected, sort_keys=True).encode()).hexdigest()


class LocalOrder(DistributedSampler):
    """The dataset is already rank-local. Prevent another distributed split."""
    def __init__(self, data, seed, rank, world, size, batch):
        super().__init__(data, num_replicas=world, rank=rank, seed=seed)
        self.num_samples = size // (world * batch) * batch
        if not 0 < self.num_samples <= len(data):
            raise ValueError("Local pool too small for an epoch")
        self.skip = 0

    def __iter__(self):
        epoch = self.epoch
        g = torch.Generator().manual_seed(self.seed + epoch * self.num_replicas + self.rank)
        order = torch.randperm(len(self.dataset), generator=g)
        for i in order[self.skip:self.num_samples].tolist():
            yield epoch, i

    def set_epoch(self, epoch):
        if epoch != self.epoch:
            self.skip = 0
        super().set_epoch(epoch)


class SeededRows(Dataset):
    def __init__(self, base, seed, rank, files):
        import pyarrow.parquet as pq
        self.base, self.seed, self.rank = base, seed, rank
        if sum(pq.read_metadata(path).num_rows for path in files) != len(base):
            raise ValueError("Local row count mismatch")

    def __len__(self):
        return len(self.base)

    def __getitem__(self, position):
        epoch, i = position
        # Only the CPU generator is used in worker transforms. Mix all fields
        # before seeding so different epochs do not share lower seed bits.
        seed = hashlib.blake2b(f"{self.seed}/{self.rank}/{epoch}/{i}".encode(), digest_size=8).digest()
        torch.default_generator.manual_seed(int.from_bytes(seed, "little"))
        return self.base[i]


class RestartLoader(DataLoader):
    def state_dict(self):
        return {"step": self.completed, "signature": self.signature}

    def load_state_dict(self, state_dict):
        if state_dict["signature"] != self.signature:
            raise RuntimeError("Different data or batch configuration on resume")
        self.completed = state_dict["step"]
        epoch, offset = divmod(self.completed, len(self))
        self.sampler.set_epoch(epoch)
        self.sampler.skip = offset * self.batch_size


def install(train, args):
    rank, world = train._shard()
    files, digest = check_pool(args, (rank, world))
    def replace_loader(data):
        base = data.train.dataset
        ds = SeededRows(base, args.seed, rank, files)
        order = LocalOrder(ds, args.seed, rank, world, args.epoch_size, args.batch_size)
        loader = RestartLoader(ds, sampler=order, batch_size=args.batch_size, drop_last=True,
                               num_workers=args.workers, persistent_workers=args.workers > 0,
                               pin_memory=True, generator=torch.Generator().manual_seed(args.seed + rank))
        loader.completed = 0
        loader.signature = (digest, world, args.seed, args.batch_size, args.epoch_size,
                            args.caption_views, args.max_len, args.objective, tuple(args.views))
        # train.py computes the schedule from the unsharded loader first.
        assert len(loader) == len(data.train) // world
        data.train = loader
    return replace_loader


class CommitBatches(Callback):
    def on_load_checkpoint(self, trainer, pl_module, checkpoint):
        # The scheduler can initialise the iterator before Lightning restores
        # the loop. Retain the original cursor even if setup_data then returns early.
        states = checkpoint["loops"]["fit_loop"]["state_dict"]["combined_loader"]
        if len(states) != 1 or states[0]["step"] != checkpoint["global_step"]:
            raise RuntimeError("Missing or stale training cursor")
        self.restored = states[0]

    def on_train_start(self, trainer, pl_module):
        loader = trainer.train_dataloader
        if trainer.global_step:
            loader.load_state_dict(self.restored)
            # Drop prefetched batches from the scheduler's early iterator.
            iter(trainer.fit_loop._data_fetcher)
        if (loader.completed != trainer.global_step or loader.sampler.rank != trainer.global_rank
                or trainer.world_size != loader.sampler.num_replicas):
            raise RuntimeError(f"Cursor {loader.completed}/{trainer.global_step}, rank "
                               f"{loader.sampler.rank}/{trainer.global_rank}, world "
                               f"{loader.sampler.num_replicas}/{trainer.world_size}")
        if hasattr(pl_module, "model") and pl_module.model.sigreg.ep.world_size != 1:
            raise RuntimeError("Expected local SIGReg")
        print("RECAP_CURSOR", trainer.global_rank, loader.completed, loader.sampler.epoch,
              loader.sampler.skip, flush=True)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        # Use the same dropout sequence on replay without dependence on val/loader RNG.
        step, rank = trainer.global_step, trainer.global_rank
        torch.cuda.manual_seed((int(pl_module.hparams["seed"]) * 10000000 + step) * trainer.world_size + rank)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loader = trainer.train_dataloader
        if trainer.global_step != loader.completed + 1:
            raise RuntimeError("Unexpected optimizer step")
        loader.completed = trainer.global_step
