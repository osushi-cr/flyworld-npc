from dataclasses import dataclass
import time
import tracemalloc

import numpy as np
import torch
from torch import nn

from flyworld.models.flyworld import MaskedLinear


@dataclass(frozen=True)
class ProfileResult:
    mean_latency_ms: float
    p95_latency_ms: float
    peak_memory_bytes: int
    operations: int
    trainable_parameters: int


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def validate_parameter_budget(counts: dict[str, int], tolerance: float = 0.05) -> None:
    if not counts:
        raise ValueError("parameter budget requires model counts")
    reference_name, reference = next(iter(counts.items()))
    for name, count in counts.items():
        difference = abs(count - reference) / max(reference, 1)
        if difference > tolerance:
            raise ValueError(
                f"parameter budget mismatch: {name}={count}, "
                f"{reference_name}={reference}"
            )


def _manual_operations(model: nn.Module, sequence: int, batch: int) -> int:
    operations = 0
    for module in model.modules():
        if isinstance(module, MaskedLinear):
            operations += int(module.mask.count_nonzero().item()) * 2 * batch * sequence
        elif isinstance(module, nn.Linear):
            operations += (
                module.in_features * module.out_features * 2 * batch * sequence
            )
        elif isinstance(module, nn.LSTM):
            operations += (
                8
                * module.input_size
                * module.hidden_size
                * batch
                * sequence
            )
    return operations


def profile_inference(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    warmup: int = 5,
    iterations: int = 20,
) -> ProfileResult:
    model.eval()
    profiled_flops = 0
    profiled_memory = 0
    with torch.inference_mode():
        for _ in range(warmup):
            model(*batch)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU],
            profile_memory=True,
            with_flops=True,
        ) as profiler:
            model(*batch)
        for event in profiler.key_averages():
            profiled_flops += int(event.flops or 0)
            profiled_memory = max(profiled_memory, int(event.cpu_memory_usage))
        tracemalloc.start()
        timings = []
        for _ in range(iterations):
            start = time.perf_counter_ns()
            model(*batch)
            timings.append((time.perf_counter_ns() - start) / 1_000_000)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    sequence = int(batch[0].shape[1])
    batch_size = int(batch[0].shape[0])
    return ProfileResult(
        mean_latency_ms=float(np.mean(timings)),
        p95_latency_ms=float(np.percentile(timings, 95)),
        peak_memory_bytes=max(int(peak), profiled_memory),
        operations=max(
            _manual_operations(model, sequence, batch_size),
            profiled_flops,
        ),
        trainable_parameters=count_trainable_parameters(model),
    )
