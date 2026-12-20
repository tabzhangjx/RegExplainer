import torch

from explainers.mixing import edge_features, mix_graphs


def test_transposed_edges_and_ownership():
    edge = torch.tensor([[0], [1]])
    graph, own, donor = mix_graphs(edge, edge, 2, 2, 0)
    assert graph.tolist() == [[1, 3], [0, 2]]
    assert own.tolist() == [1, 0]
    assert donor.tolist() == [0, 1]
    features = edge_features(graph, torch.arange(4)[:, None], own)
    assert features.tolist() == [[1, 0], [0, 0]]


def test_all_cross_edges_belong_to_donor():
    edge = torch.tensor([[0], [1]])
    graph, own, donor = mix_graphs(edge, edge, 2, 2, 1)
    assert graph.shape == (2, 10)
    assert own.sum().item() == 1 and donor.sum().item() == 9
