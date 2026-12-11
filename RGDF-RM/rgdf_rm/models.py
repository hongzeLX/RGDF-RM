from __future__ import annotations
import torch
class ScalarNet(torch.nn.Module):
    def __init__(self,equation,hidden=64,activation='elu',layers=3):
        super().__init__(); self.equation=equation;self.T=float(equation.T)
        a={'elu':torch.nn.ELU,'tanh':torch.nn.Tanh}[activation.lower()]
        seq=[];inp=equation.nx+1
        for _ in range(layers):seq.extend([torch.nn.Linear(inp,hidden),a()]);inp=hidden
        seq.append(torch.nn.Linear(inp,1))
        self.core=torch.nn.Sequential(*seq)
    def forward(self,tx):
        return self.equation.g(tx[:,1:])+(self.T-tx[:,:1])*self.core(tx)
