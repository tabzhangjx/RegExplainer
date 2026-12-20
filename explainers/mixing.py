"""Graph-pair construction for the contrastive explainer."""

import random

import torch


def mix_graphs(first, second, n_first, n_second, probability):
    """Return COO edges sorted as in the original transposed SparseTensor, plus ownership masks."""
    adjacency = torch.zeros(
        n_first + n_second, n_first + n_second, dtype=torch.bool, device=first.device
    )
    adjacency[first[0], first[1]] = True
    adjacency[second[0] + n_first, second[1] + n_first] = True
    links = torch.tensor(
        [random.random() < probability for _ in range(n_first * n_second)],
        dtype=torch.bool,
        device=first.device,
    ).view(n_first, n_second)
    adjacency[:n_first, n_first:] = links
    adjacency[n_first:, :n_first] = links.T
    edges = adjacency.T.nonzero().T.contiguous()
    # Cross-graph links belong to the donor mask.
    own = (edges < n_first).all(dim=0).long()
    return edges, own, 1 - own


def edge_features(edges, embeddings, mask):
    pairs = torch.cat([embeddings[edges[0]], embeddings[edges[1]]], dim=1)
    return pairs * mask[:, None]
