"""GELATO training subproblems and inference budgets."""

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from gscbench.core.dataset import GraphPair
from gscbench.core.paths import project_root
from gscbench.models.gelato import GelatoDataAdapter, GelatoModel
from gscbench.models.gelato.src.subproblem import _walk_features, _wl_colors, build_subproblem
from gscbench.runners.experiment_setup import load_model_config_data, load_model_defaults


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


def test_walk_features_and_wl_refinement():
    graph = path_graph(3)
    x = _walk_features(graph.x, graph.edge_index)
    assert x[:, -6:].tolist() == [[0, 1, 0, 2, 0, 4], [0, 2, 0, 4, 0, 8], [0, 1, 0, 2, 0, 4]]
    # Reference labels for the six walk features and five WL rounds.
    assert _wl_colors(x, graph.edge_index, graph.edge_attr).tolist() == [6394363595673894989, -1277742565279083106, 6394363595673894989]


def test_wl_filter_preserves_gnn_inputs():
    graph = path_graph(3)
    for last_label, count in [(2, 9), (57, 7)]:
        # Reference WL weights repeat every 57 columns, unlike the network inputs.
        graph.x = F.one_hot(torch.tensor([0, 1, last_label]), num_classes=97).float()
        data = build_subproblem(graph, graph, torch.arange(3), torch.empty(0, dtype=torch.long))
        assert torch.equal(data.x[:3, :-2], graph.x)
        assert data.edge_label.numel() == count
        assert data.edge_label.sum() == 3


def test_partial_mapping_leaves_a_positive_and_skips_deletions(monkeypatch):
    graph = path_graph(3)
    pairs = [
        GraphPair(graph, graph, 6, {"gt_mappings": [[-1, -1, -1]]}),
        GraphPair(graph, graph, 4, {"gt_mappings": [[-1, -1, -1], [0, -1, 2]]}),
    ]
    monkeypatch.setattr("random.randint", lambda low, high: high)
    monkeypatch.setattr("random.sample", lambda nodes, k: [0, 2])
    monkeypatch.setattr("random.choice", lambda values: values[0])
    batch = GelatoDataAdapter(1).collate(pairs)
    assert batch.graph_1.num_graphs == 2
    assert batch.instances.num_graphs == 1
    assert batch.instances.edge_label_index[:, batch.instances.edge_label.bool()].tolist() == [[0], [3]]


def test_batch_link_loss_is_independent_of_inference_branches(monkeypatch):
    monkeypatch.setattr("random.randint", lambda low, high: 0)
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


def test_only_training_samples_subproblems(monkeypatch):
    graph = path_graph(3)
    pair = GraphPair(graph, graph, 0, {"gt_mappings": [[0, 1, 2]]})
    draws = []

    def draw(low, high):
        draws.append((low, high))
        return 0

    monkeypatch.setattr("random.randint", draw)
    model = GelatoModel({"input_dim": 1, "hidden_dim": 16, "num_layers": 2, "inference_branches": 1})
    model.module.eval()
    with torch.no_grad():
        batch = GelatoDataAdapter(1).collate([pair])
    model.evaluation_step(batch)
    assert not draws
    model.module.train()
    model.training_step(batch, compute_loss=None)["loss"].backward()
    assert draws == [(0, 2)]
    assert torch.equal(batch.graph_1.edge_index, graph.edge_index)


def test_inference_branch_defaults_and_checkpoint(tmp_path):
    root = project_root()
    defaults = load_model_defaults(root, "gelato")
    config = load_model_config_data(root, "gelato", "tu_MUTAG")
    assert defaults["inference_branches"] == 32
    assert config["inference_branches"] == 1

    checkpoint = tmp_path / "gelato.pt"
    torch.save({"model_config": {**config, "inference_branches": 8}}, checkpoint)
    restored = load_model_config_data(root, "gelato", "tu_MUTAG", checkpoint=str(checkpoint))
    assert restored["inference_branches"] == 8
