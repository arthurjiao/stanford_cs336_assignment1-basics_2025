import torch
from torch import Tensor
from torch.nn import Module
import math
from einops import einsum

from cs336_basics.softmax import Softmax


class Attention(Module):
    def __init__(self, d_k, device = None):
        super().__init__()
        self.device = device
        self.d_k=d_k


    def forward(self, q: Tensor, k: Tensor, v: Tensor, mask:Tensor):
        if self.device is not None:
            q=q.to(self.device)
            k=k.to(self.device)
            v=v.to(self.device)

        model = Softmax(-1, device=self.device)
        scores = einsum(q, k, "... l d, ... m d -> ... l m") / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))
        attn = model.forward(scores)

        return einsum(attn, v, "... l in, ... in out -> ... l out")


