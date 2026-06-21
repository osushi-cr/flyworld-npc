import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from flyworld.checkpoint import save_checkpoint
from flyworld.dataset import SequenceDataset
from flyworld.models.factory import create_world_model
from flyworld.seed import set_global_seed
from flyworld.training.pretrain import EarlyStopping, evaluate_epoch, train_epoch


MODEL_NAMES = (
    "flyworld",
    "flyworld_compact",
    "flyworld_compact_low_rank",
    "lstm",
    "transformer",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-updates", type=int, default=10_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    set_global_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    model = create_world_model(args.model)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loader = DataLoader(
        SequenceDataset(args.dataset, sequence_length=16, death_horizon=10),
        batch_size=32,
        shuffle=True,
    )
    validation_loader = DataLoader(
        SequenceDataset(args.validation, sequence_length=16, death_horizon=10),
        batch_size=32,
    )
    stopper = EarlyStopping()
    (args.output / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2)
    )
    metrics_path = args.output / "metrics.jsonl"
    update_count = 0
    epoch = 0
    while update_count < args.max_updates:
        remaining_updates = args.max_updates - update_count
        train_metrics = train_epoch(
            model,
            train_loader,
            optimizer,
            "cpu",
            max_batches=remaining_updates,
        )
        validation_metrics = evaluate_epoch(model, validation_loader, "cpu")
        update_count += train_metrics["updates"]
        record = {
            "epoch": epoch,
            "updates": update_count,
            "train_total": train_metrics["total"],
            **{
                f"validation_{name}": value
                for name, value in validation_metrics.items()
            },
        }
        with metrics_path.open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        save_checkpoint(
            args.output / "last.pt",
            model,
            optimizer,
            epoch,
            environment_state={},
        )
        if validation_metrics["total"] <= stopper.best_loss:
            save_checkpoint(
                args.output / "best.pt",
                model,
                optimizer,
                epoch,
                environment_state={},
            )
        if stopper.update(validation_metrics["total"]):
            break
        epoch += 1
    if args.model == "flyworld":
        (args.output / "connection-graph.json").write_text(
            json.dumps(model.connection_graph(), indent=2)
        )


if __name__ == "__main__":
    main()
