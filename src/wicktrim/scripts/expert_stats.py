#!/usr/bin/env python3
"""expert_stats.py: read one mixture-of-experts weight's statistics, expert by expert. Used by plain_drift.py.

hess_hf.py saves one file for each expert weight. It holds, for every expert:

  n            how many counted words were sent to this expert
  H_in         [E, K, K]  what goes in:  the mean of x x^T over those words
  H_out        [E, N, N]  what comes out: the mean of g g^T, g being the slope of the loss at the weight's output
  H_out_diag   [E, N]     only the diagonal of H_out, where the full matrix would be too big

An expert that was picked for only a few words has statistics too noisy to use, so it gets the average over all experts,
weighted by how often each was picked."""

import os

import torch


class DiagH:
    """Diagonals [E, N] that hand out one expert's [N, N] matrix at a time. All at once, 512 experts 4096 wide would take
    about 34 GB for each weight."""

    def __init__(self, d):
        self.d = d

    def __getitem__(self, e):
        return torch.diag(self.d[e])


def expert_hessians(a, name, K, N, E):
    """(H_in, H_out or None, words sent to each expert) for the weight `name`, from the folder a.hess.
    Experts with fewer than a.min_rows words get the average."""
    p = os.path.join(a.hess or "", name + ".pt")
    if not os.path.exists(p):
        raise SystemExit(f"expert_stats: no statistics for {name} in {a.hess}: run hess_hf.py for this layer first")
    h = torch.load(p)
    n = h["n"].double()
    share = (n / n.sum().clamp(min=1)).float()
    few = n < a.min_rows
    Hi = h["H_in"].float()
    Hi[few] = torch.einsum("e,eij->ij", share, Hi)
    Ho = h.get("H_out")
    if Ho is not None:
        Ho = Ho.float()
        Ho[few] = torch.einsum("e,eij->ij", share, Ho)
    elif h.get("H_out_diag") is not None:
        d = h["H_out_diag"].float()
        d[few] = torch.einsum("e,ei->i", share, d)
        Ho = DiagH(d)
    if few.any():
        print(
            f"expert_stats: {name}: {int(few.sum())} of {E} experts had under {a.min_rows} words, they take the average",
            flush=True,
        )
    return Hi, Ho, n.tolist()
