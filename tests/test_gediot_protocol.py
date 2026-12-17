"""Regression tests for the distinction between GEDIOT supervision and reporting."""
import torch
from torch.nn import functional as F
from torch_geometric.data import Data

from gscbench.core.dataset import GraphPair
from gscbench.core.paths import project_root
from gscbench.models.gediot import GEDIOTDataAdapter, GEDIOTModel
from gscbench.models.gediot.wrapper import fixed_mapping_loss
from gscbench.runners.experiment_setup import load_model_config_data


def graph(n):
    edges = torch.stack((torch.arange(n - 1), torch.arange(1, n)))
    return Data(x=torch.arange(n).float().view(-1, 1), num_nodes=n,
                edge_index=torch.cat((edges, edges.flip(0)), dim=1))


def pairs():
    x, y = graph(3), graph(4)
    return [
        GraphPair(x, y, 2, {"gt_mappings": [[0, 1, 2]]}),
        GraphPair(y, x, 2, {"gt_mappings": [[0, 1, 2, -1]]}),
        GraphPair(x, x, 0, {"gt_mappings": [[0, 1, 2]]}),
    ]


def mse(prediction, target, loss_name):
    assert loss_name == "mse"
    return F.mse_loss(prediction, target)


def test_default_linear_targets_and_raw_evaluation():
    cfg = load_model_config_data(project_root(), "gediot", "tu_MUTAG")
    assert cfg["normalize_target"] is False and cfg["matching_loss"] == "fixed_mapping"
    model = GEDIOTModel(dict(cfg, input_dim=1))
    samples = pairs()
    batch = GEDIOTDataAdapter(1).collate(samples)
    assert batch.hb.tolist() == [7., 7., 5.]
    assert batch.targets.tolist() == [2., 2., 0.]
    assert samples[0].graph_1.edge_index.shape[1] == 4
    assert torch.equal(batch.matching_targets[0], batch.matching_targets[1])
    for g in batch.graph_1.to_data_list() + batch.graph_2.to_data_list():
        src, dst = g.edge_index
        assert sorted(src[src == dst].tolist()) == list(range(g.num_nodes))

    model.module.eval()
    with torch.no_grad():
        out = model.get_pairwise_outputs(batch)
        ev = model.evaluation_step(batch)
        expected = out["score"] * batch.hb
        torch.testing.assert_close(ev["predictions"], expected, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(ev["raw_predictions"], expected, atol=2e-5, rtol=1e-5)
        assert torch.equal(ev["targets"], batch.raw_targets)


def test_prediction_scale_cannot_change_linear_training():
    samples = pairs()
    results = []
    for norm in [False, True]:
        torch.manual_seed(13)
        model = GEDIOTModel(dict(input_dim=1, normalize_target=norm))
        model.module.train()
        batch = GEDIOTDataAdapter(1, normalize_target=norm).collate(samples)
        captured = []

        def capture(prediction, target, loss_name):
            captured.append((prediction, target))
            return mse(prediction, target, loss_name)

        out = model.training_step(batch, compute_loss=capture)
        score, train_target = captured[0]
        torch.testing.assert_close(train_target, batch.raw_targets / batch.hb)
        expected = score if norm else score * batch.hb
        torch.testing.assert_close(out["predictions"], expected)
        torch.testing.assert_close(out["targets"], train_target if norm else batch.raw_targets)
        grad = torch.autograd.grad(out["loss"], tuple(model.module.parameters()))
        assert all(torch.isfinite(t).all() for t in grad)
        results.append((out["loss"], *grad))
    for left, right in zip(*results):
        assert torch.equal(left, right)


def test_reference_mask_and_loss():
    target = torch.eye(3, 4)
    prediction = torch.linspace(0.1, 0.9, 12).reshape(3, 4).requires_grad_()
    torch.manual_seed(31)
    selected = (torch.rand_like(target) + target) > (1 - 3 / 9) / 2
    torch.manual_seed(31)
    loss = fixed_mapping_loss(prediction, target)
    expected = F.binary_cross_entropy_with_logits(prediction[selected], target[selected])
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.equal(prediction.grad != 0, selected)
    dense = torch.eye(2)
    torch.testing.assert_close(fixed_mapping_loss(dense, dense),
                               F.binary_cross_entropy_with_logits(dense, dense))


def test_normalized_outputs_still_report_raw_ged():
    model = GEDIOTModel(dict(input_dim=1, normalize_target=True))
    batch = GEDIOTDataAdapter(1, normalize_target=True).collate(pairs())
    model.module.eval()
    with torch.no_grad():
        result = model.evaluation_step(batch)
    torch.testing.assert_close(result["raw_predictions"], result["predictions"] * batch.hb)
    torch.testing.assert_close(result["raw_targets"], result["targets"] * batch.hb)


def test_no_matching_labels_and_mixed_sizes():
    samples = pairs()
    for sample in samples:
        sample.metadata.clear()
    model = GEDIOTModel(dict(input_dim=1))
    batch = GEDIOTDataAdapter(1).collate(samples)
    result = model.training_step(batch, compute_loss=mse)
    expected = 8 * F.mse_loss(result["predictions"] / batch.hb, batch.raw_targets / batch.hb)
    torch.testing.assert_close(result["loss"], expected)
