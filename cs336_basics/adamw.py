from typing import Dict, Any, Callable

import torch
from torch.optim import Optimizer
from torch.optim.optimizer import ParamsT


class AdamW(Optimizer):
    def __init__(self, params = None, lr = None, betas = None, eps= None, weight_decay = None):
        defaults = dict(lr=lr,betas = betas, eps = eps, weight_decay= weight_decay)
        super().__init__(params, defaults)
    def step(self, closure:Callable | None = None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                grad = p.grad.data
                state = self.state[p]
                t = state.get("t",1)
                v = state.get("v",torch.zeros_like(grad))
                m = state.get("m", torch.zeros_like(grad))
                m = m*beta1 + grad *(1-beta1)
                v = v*beta2 + grad**2 *(1-beta2)
                lr_t= lr *(1-beta2**t)**0.5/(1-beta1**t)
                p.data = p.data - lr_t *m/(v**0.5+eps)
                p.data = p.data *(1-weight_decay*lr)
                state["t"] =t+1
                state["m"] = m
                state["v"] = v
        return loss