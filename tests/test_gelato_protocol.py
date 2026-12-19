"""GELATO training subproblems and inference budgets."""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from gscbench.core.dataset import GraphPair
from gscbench.models.gelato import GelatoDataAdapter, GelatoModel
from gscbench.models.gelato.src.subproblem import build_subproblem


def path_graph(n):
    edges = torch.stack((torch.arange(n - 1), torch.arange(1, n)))
    return Data(
        x=torch.ones(n, 1),
        edge_index=torch.cat((edges, edges.flip(0)), dim=1),
        edge_attr=torch.ones(2 * (n - 1), 1),
    )


def test_partial_matching_prunes_both_endpoints():
    # Only the source endpoint of (0, 0) has an unmatched neighbor.
    graph = path_graph(4)
    data = build_subproblem(graph, graph, torch.tensor([0, 2, 1, 3]), torch.tensor([0, 2]))
    assert not torch.isin(data.edge_index, torch.tensor([0, 4])).any()
    assert data.edge_index[:, data.edge_attr[:, -1].bool()].tolist() == [[2, 5], [5, 2]]
    assert data.edge_label_index[:, data.edge_label.bool()].tolist() == [[1, 3], [6, 7]]
    assert graph.num_edges == 6


def test_symmetric_endpoints_are_not_negatives():
    graph = path_graph(3)
    data = build_subproblem(graph, graph, torch.arange(3), torch.empty(0, dtype=torch.long))
    links = data.edge_label_index.t()
    assert links[data.edge_label.bool()].tolist() == [[0, 3], [1, 4], [2, 5]]
    assert links[~data.edge_label.bool()].tolist() == [[0, 4], [1, 3], [1, 5], [2, 4]]


def test_distinct_one_hot_labels_break_symmetry():
    graph = path_graph(3)
    graph.x = F.one_hot(torch.tensor([0, 1, 57]), num_classes=97).float()
    data = build_subproblem(graph, graph, torch.arange(3), torch.empty(0, dtype=torch.long))
    assert data.edge_label.numel() == 9
    assert data.edge_label.sum() == 3


def test_batch_link_loss_is_independent_of_inference_branches(monkeypatch):
    monkeypatch.setattr("random.randrange", lambda n: 0)
    a, b = path_graph(3), path_graph(4)
    pairs = [
        GraphPair(a, a, 0, {"gt_mappings": [[0, 1, 2]]}),
        GraphPair(b, a, 2, {"gt_mappings": [[0, 1, 2, -1]]}),
    ]
    batch = GelatoDataAdapter(1).collate(pairs)
    model = GelatoModel({"input_dim": 1, "hidden_dim": 16, "num_layers": 2, "inference_branches": 1})
    other = deepcopy(model)
    other.config["inference_branches"] = 32
    labels = batch.instances.edge_label
    assert labels.sum() == 6
    weight = (labels == 0).sum() / labels.sum()
    with torch.no_grad():
        logits = deepcopy(model.module)(batch.instances)
    expected = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight)
    for candidate in (model, other):
        loss = candidate.training_step(batch, compute_loss=None)["loss"]
        torch.testing.assert_close(loss, expected)
        loss.backward()
    assert any(p.grad.abs().sum() > 0 for p in model.module.parameters())
    for p, q in zip(model.module.parameters(), other.module.parameters()):
        assert torch.equal(p.grad, q.grad)


def test_evaluation_skips_supervision():
    graph = path_graph(3)
    pair = GraphPair(graph, graph, 0, {"gt_mappings": [[0, 1, 2]]})
    with torch.no_grad():
        batch = GelatoDataAdapter(1).collate([pair])
    assert batch.instances is None
    assert torch.equal(batch.graph_1.edge_index, graph.edge_index)
