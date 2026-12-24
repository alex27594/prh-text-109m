"""Run one pinned recipe under an eight-process launcher."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType

import stable_pretraining as spt
from lightning.pytorch import seed_everything

import recap_resume
from prepare import verified_bert

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["G", "B", "N"])
    parser.add_argument("source", type=Path, help="checkout of prh-proof")
    parser.add_argument("output", type=Path)
    parser.add_argument("--resume", type=Path)
    launch = parser.parse_args()
    args = json.loads((HERE / "recipes.json").read_text())[launch.arm]
    args += ["--cache-dir", str(launch.output.resolve())]
    if launch.resume:
        args += ["--resume", str(launch.resume.resolve(strict=True))]
    os.environ["PRH_CKPT_EVERY"] = "1000"
    os.environ["WANDB_MODE"] = "disabled"
    # prh.models reads this variable at import time.
    os.environ["PRH_TOKENIZER"] = str(verified_bert(Path(os.environ["EVAL_ASSETS"])))
    sys.path.insert(0, str(launch.source.resolve()))
    spec = importlib.util.spec_from_file_location("reference_train", launch.source / "train.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    cfg = train.parse_args(args)
    seed_everything(cfg.seed, workers=True)
    install = recap_resume.install(train, cfg)

    def manager(*, trainer, **kwargs):
        install(kwargs["data"])
        trainer["logger"] = False
        trainer["callbacks"].insert(0, {"_target_": "recap_resume.CommitBatches"})
        trainer["callbacks"].append({"_target_": "budget_metrics.BudgetMetrics"})
        return spt.Manager(trainer=trainer, **kwargs)

    train.spt = ModuleType(spt.__name__)
    vars(train.spt).update(vars(spt))
    train.spt.Manager = manager
    train.main(args)


if __name__ == "__main__":
    main()
