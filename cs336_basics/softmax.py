import torch
from torch import Tensor
from torch.nn import Module
import math


class Softmax(Module):
    def __init__(self, dim, device = None):
        super().__init__()
        self.device = device
        self.dim=dim


    def forward(self, x: Tensor):
        if self.device is not None:
            x.to(self.device)
        x_max = x.max(dim= self.dim, keepdim=True).values
        x_exp=torch.exp(x-x_max)
        x_sum=x_exp .sum(dim= self.dim, keepdim=True)

        return x_exp/x_sum

