from dataclasses import dataclass

import torch

from flyworld.models.heads import world_model_loss


class TrainingFailure(RuntimeError):
    pass


def _move_batch(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def train_epoch(model, loader, optimizer, device, max_batches=None):
    model.train()
    totals = []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        batch = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["tiles"], batch["internal"], batch["action"])
        losses = world_model_loss(output, batch)
        if not torch.isfinite(losses["total"]):
            raise TrainingFailure("non-finite loss")
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        totals.append(losses["total"].detach().item())
    if not totals:
        raise TrainingFailure("empty training loader")
    return {"total": sum(totals) / len(totals), "updates": len(totals)}


def evaluate_epoch(model, loader, device):
    model.eval()
    totals = {
        "tiles": [],
        "internal": [],
        "reward": [],
        "death": [],
        "total": [],
    }
    with torch.inference_mode():
        for batch in loader:
            batch = _move_batch(batch, device)
            output = model(batch["tiles"], batch["internal"], batch["action"])
            losses = world_model_loss(output, batch)
            if not all(torch.isfinite(loss) for loss in losses.values()):
                raise TrainingFailure("non-finite loss")
            for name, loss in losses.items():
                totals[name].append(loss.item())
    if not totals["total"]:
        raise TrainingFailure("empty evaluation loader")
    return {
        name: sum(values) / len(values)
        for name, values in totals.items()
    }


@dataclass
class EarlyStopping:
    patience: int = 10
    best_loss: float = float("inf")
    stale_epochs: int = 0

    def update(self, validation_loss: float) -> bool:
        if validation_loss < self.best_loss:
            self.best_loss = validation_loss
            self.stale_epochs = 0
            return False
        self.stale_epochs += 1
        return self.stale_epochs >= self.patience
