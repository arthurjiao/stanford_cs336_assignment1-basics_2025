import math
import os
from typing import Iterable, BinaryIO, IO, Dict, Tuple, List

import numpy as np
import numpy.typing as npt
import torch


def lr_schedule(
        it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int):
    if it <  warmup_iters:
        lr = max_learning_rate* it/ warmup_iters
    elif it <= cosine_cycle_iters:
        lr = min_learning_rate + 0.5 * (1+ math.cos(math.pi*(it-warmup_iters)/(cosine_cycle_iters-warmup_iters)))* (max_learning_rate-min_learning_rate)
    else:
        lr =min_learning_rate
    return lr

def grad_clip(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float):
    grads = [para.grad for para in parameters if para.grad is not None]
    norm = 0
    for grad in grads:
        norm += torch.sum(grad ** 2)
    coef = torch.min(torch.ones_like(norm), max_l2_norm/(torch.sqrt(norm)+1e-6))
    for grad in grads:
        grad *= coef
def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = torch.device(device)
    upper =dataset.shape[0]- context_length
    starts =np.random.randint(low = 0, high = upper, size = batch_size)
    x = torch.from_numpy(np.array([dataset[s: s+context_length] for s in starts])).to(dtype= torch.long, device=dev)
    y = torch.from_numpy(np.array([dataset[s+1: s + 1+ context_length] for s in starts])).to(dtype=torch.long, device=dev)
    return x, y

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes]):
    obj = {
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'iteration': iteration
    }
    torch.save(obj, out)

def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    obj= torch.load(src)
    model.load_state_dict(obj['model'])
    optimizer.load_state_dict(obj['optimizer'])
    return obj['iteration']

def save_vocab_and_merge(
    vocab: Dict[int, bytes],
    merges: List[Tuple[bytes, bytes]],
    path: str,
    name: str="token_data.pt"):
    obj = {
        'vocab':vocab,
        'merges': merges
    }
    torch.save(obj, path + name)

def load_vocab_and_merge(path: str ):
    data = torch.load( path + "token_data.pt")
    return data['vocab'], data['merges']