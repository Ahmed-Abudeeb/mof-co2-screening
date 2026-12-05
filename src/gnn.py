"""Building-block graph neural network for hMOFs (pure PyTorch, no PyG needed).

Each MOF is represented by its MOFid SMILES: the molecular graphs of its organic
linkers plus the metal-node fragment (e.g. [Zn][O]([Zn])([Zn])[Zn]). A GIN-style
message-passing network (Xu et al., ICLR 2019) embeds that graph; the pooled
embedding is concatenated with the pore-geometry block (which a molecular graph
cannot see: pore size, void fraction, catenation, topology) and fed to a
multitask head predicting log10(S) and the working capacity.

Why not a full crystal graph (CGCNN / MOFTransformer)? With ~100-450 atoms per
unit cell and ~10^5 MOFs, periodic crystal graphs need hours of GPU time. The
building-block graph keeps the chemistry (functional groups, linker size,
node identity) at a fraction of the cost, and the geometry block supplies the
periodic information. This mirrors the "MOFid + geometry" representation of
Bucior et al. and the hybrid inputs of MOFTransformer (Kang et al., 2023).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem

from features import _mol

ELEMENTS = ["C", "H", "N", "O", "F", "Cl", "Br", "I", "S", "Zn", "Cu", "V", "Zr", "other"]
N_ATOM_FEATS = len(ELEMENTS) + 6 + 5 + 3 + 1 + 1


def _one_hot(v, choices):
    out = [0.0] * len(choices)
    out[choices.index(v) if v in choices else len(choices) - 1] = 1.0
    return out


def atom_features(a: Chem.Atom) -> list[float]:
    return (
        _one_hot(a.GetSymbol(), ELEMENTS)
        + _one_hot(min(a.GetDegree(), 5), [0, 1, 2, 3, 4, 5])
        + _one_hot(min(a.GetTotalNumHs(), 4), [0, 1, 2, 3, 4])
        + _one_hot(int(np.sign(a.GetFormalCharge())), [-1, 0, 1])
        + [float(a.GetIsAromatic())]
        + [float(a.IsInRing())]
    )


def smiles_to_graph(mofid: str) -> tuple[np.ndarray, np.ndarray]:
    """MOFid -> (node features [n, F], edge_index [2, 2E]) of all building blocks."""
    smiles = mofid.partition(" ")[0]
    xs, edges, offset = [], [], 0
    for frag in smiles.split("."):
        mol = _mol(frag)
        if mol is None:
            continue
        xs.extend(atom_features(a) for a in mol.GetAtoms())
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx() + offset, b.GetEndAtomIdx() + offset
            edges += [(i, j), (j, i)]
        offset += mol.GetNumAtoms()
    if not xs:  # should not happen, keep a dummy node
        xs = [[0.0] * N_ATOM_FEATS]
    x = np.asarray(xs, dtype=np.float32)
    ei = np.asarray(edges, dtype=np.int64).T if edges else np.zeros((2, 0), dtype=np.int64)
    return x, ei


class GraphStore:
    """Caches one graph per unique MOFid and collates mini-batches."""

    def __init__(self, mofids: list[str]):
        uniq = sorted(set(mofids))
        self.index = {m: i for i, m in enumerate(uniq)}
        self.graphs = [smiles_to_graph(m) for m in uniq]
        self.gid = np.array([self.index[m] for m in mofids])

    def batch(self, rows: np.ndarray):
        xs, eis, bvec, off = [], [], [], 0
        for k, r in enumerate(rows):
            x, ei = self.graphs[self.gid[r]]
            xs.append(x)
            eis.append(ei + off)
            bvec.append(np.full(len(x), k))
            off += len(x)
        return (
            torch.from_numpy(np.concatenate(xs)),
            torch.from_numpy(np.concatenate(eis, axis=1)),
            torch.from_numpy(np.concatenate(bvec)),
        )


class GINLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, h, edge_index):
        agg = torch.zeros_like(h).index_add_(0, edge_index[1], h[edge_index[0]])
        return h + self.mlp((1 + self.eps) * h + agg)  # residual


class MOFGNN(nn.Module):
    def __init__(self, n_tab: int, hidden: int = 128, layers: int = 4, n_out: int = 2, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Linear(N_ATOM_FEATS, hidden)
        self.convs = nn.ModuleList([GINLayer(hidden) for _ in range(layers)])
        self.tab = nn.Sequential(nn.Linear(n_tab, hidden), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, 256), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, n_out),
        )

    def forward(self, x, edge_index, batch, tab):
        h = self.embed(x)
        for conv in self.convs:
            h = conv(h, edge_index)
        n_graphs = tab.shape[0]
        sum_pool = torch.zeros(n_graphs, h.shape[1]).index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=n_graphs).clamp(min=1).unsqueeze(1)
        return self.head(torch.cat([sum_pool / 10.0, sum_pool / counts, self.tab(tab)], dim=1))
