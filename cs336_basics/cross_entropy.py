import torch
from torch import Tensor
from torch.nn import Module


class CrossEntropy(Module):
    def __init__(self, device = None):
        super().__init__()
        self.device = device

    def forward(self,x:Tensor, target:Tensor):
        b= x.shape[0]
        x = x - torch.max(x, dim = -1, keepdim= True).values

        return (-x[torch.arange(b).to(x.device), target] +torch.log(torch.exp(x).sum(dim = -1))).mean(dim=0)
