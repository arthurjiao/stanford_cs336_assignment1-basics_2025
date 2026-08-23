import torch
from torch import Tensor
from torch.nn import Module
from einops import einsum
import math


class RoEP(Module):
    def __init__(self, theta: float, d_k:int,max_seq_len:int, device=None):
        super().__init__()
        self.device = device
        self.d_k=d_k
        seq = torch.range(1,int(d_k/2))
        max_seq = torch.range(0,max_seq_len)
        seq = torch.pow(theta, 1.0*(seq*2-2)/d_k)
        if device is None:
            self.sin = torch.sin(max_seq.unsqueeze(1) * (1/seq).unsqueeze(0))
            self.cos = torch.cos(max_seq.unsqueeze(1) * (1/seq).unsqueeze(0))
        else:
            self.sin = torch.sin(max_seq.unsqueeze(1) * (1/seq).unsqueeze(0)).to(device)
            self.cos = torch.cos(max_seq.unsqueeze(1) * (1/seq).unsqueeze(0)).to(device)

    def forward(self, x: Tensor, token_positions: Tensor) -> Tensor:
        seq_len = token_positions.shape[-1]
        if self.device is not None:
            x = x.to(self.device)
        x_even = x[...,0::2]
        x_odd = x[...,1::2]
        x_cos = self.cos[:seq_len]
        x_sin = self.sin[:seq_len]

        x_ro=torch.stack([x_cos * x_even - x_sin * x_odd, x_sin * x_even + x_cos * x_odd], dim=-1)
        return x_ro.flatten( -2)
