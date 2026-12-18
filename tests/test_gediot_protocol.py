"""Regression tests for the distinction between GEDIOT supervision and reporting."""
import pytest
import torch
from torch.nn import functional as F
from torch_geometric.data import Data

from gscbench.core.dataset import GraphPair
from gscbench.core.losses import fixed_mapping_loss
from gscbench.core.paths import project_root
from gscbench.models.gediot import GEDIOTDataAdapter, GEDIOTModel
from gscbench.models.gediot.src import GEDGW
from gscbench.models.gediot.src.layers import OTLayer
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


@pytest.mark.parametrize("num_columns", [3, 4, 6])
def test_sinkhorn_matches_individual_pairs(num_columns):
    layer = OTLayer()
    costs = torch.linspace(-0.5, 0.5, 6 * num_columns).view(2, 3, num_columns)
    batched = layer(costs)
    individual = torch.stack([layer(cost) for cost in costs])
    torch.testing.assert_close(batched, individual)
    torch.testing.assert_close(batched.sum(dim=-1), torch.ones(2, 3))


def test_default_linear_targets_and_raw_evaluation():
    cfg = load_model_config_data(project_root(), "gediot", "tu_MUTAG")
    assert cfg["normalize_target"] is False and cfg["matching_loss"] == "fixed_mapping"
    model = GEDIOTModel(dict(cfg, input_dim=1))
    samples = pairs()
    batch = GEDIOTDataAdapter(1).collate(samples)
    assert batch.upper_bounds.tolist() == [7., 7., 5.]
    assert batch.targets.tolist() == [2., 2., 0.]
    assert samples[0].graph_1.edge_index.shape[1] == 4
    assert torch.equal(batch.matching_targets[0], batch.matching_targets[1])
    for g in batch.graph_1.to_data_list() + batch.graph_2.to_data_list():
        src, dst = g.edge_index
        assert sorted(src[src == dst].tolist()) == list(range(g.num_nodes))

    model.module.eval()
    with torch.no_grad():
        scores = [
            model.module(model.pack_pair(batch, i, batch.graph_1[i], batch.graph_2[i]))[0]
            for i in range(len(samples))
        ]
        ev = model.evaluation_step(batch)
        expected = torch.cat(scores) * batch.upper_bounds
        torch.testing.assert_close(ev["predictions"], expected, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(ev["raw_predictions"], expected, atol=2e-5, rtol=1e-5)
        assert torch.equal(ev["targets"], batch.raw_targets)


def test_prediction_scale_cannot_change_linear_training():
    samples = pairs()
    results = []
    for variant, norm in [("iot", False), ("iot", True), ("hot", False), ("hot", True)]:
        torch.manual_seed(13)
        model = GEDIOTModel(dict(input_dim=1, variant=variant, normalize_target=norm))
        model.module.train()
        batch = GEDIOTDataAdapter(1, variant=variant, normalize_target=norm).collate(samples)
        captured = []

        def capture(prediction, target, loss_name):
            captured.append((prediction, target))
            return mse(prediction, target, loss_name)

        out = model.training_step(batch, compute_loss=capture)
        score, train_target = captured[0]
        torch.testing.assert_close(train_target, batch.raw_targets / batch.upper_bounds)
        expected = score if norm else score * batch.upper_bounds
        torch.testing.assert_close(out["predictions"], expected)
        torch.testing.assert_close(out["targets"], train_target if norm else batch.raw_targets)
        grad = torch.autograd.grad(out["loss"], tuple(model.module.parameters()))
        assert all(torch.isfinite(t).all() for t in grad)
        results.append((out["loss"], *grad))
    for result in results[1:]:
        for left, right in zip(results[0], result):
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
    torch.testing.assert_close(result["raw_predictions"], result["predictions"] * batch.upper_bounds)
    torch.testing.assert_close(result["raw_targets"], result["targets"] * batch.upper_bounds)


def test_empty_sampled_mask_keeps_full_loss():
    torch.manual_seed(0)
    target = torch.zeros(1, 1)
    prediction = torch.ones_like(target)
    torch.testing.assert_close(
        fixed_mapping_loss(prediction, target),
        F.binary_cross_entropy_with_logits(prediction, target),
    )


def test_no_matching_labels_and_mixed_sizes():
    samples = pairs()
    for sample in samples:
        sample.metadata.clear()
    model = GEDIOTModel(dict(input_dim=1))
    batch = GEDIOTDataAdapter(1).collate(samples)
    result = model.training_step(batch, compute_loss=mse)
    expected = 8 * F.mse_loss(result["predictions"] / batch.upper_bounds, batch.raw_targets / batch.upper_bounds)
    torch.testing.assert_close(result["loss"], expected)


@pytest.mark.parametrize("normalize", [False, True])
def test_hot_combines_raw_distances_before_reporting(normalize):
    samples = pairs()
    models, batches = {}, {}
    for variant in ("iot", "hot", "gw"):
        cfg = load_model_config_data(project_root(), "gediot", "tu_MUTAG", explicit_variant=variant)
        model = GEDIOTModel(dict(cfg, input_dim=1, normalize_target=normalize))
        assert model.requires_training == (variant != "gw")
        model.module.eval()
        models[variant] = model
        batches[variant] = GEDIOTDataAdapter(
            1, variant=variant, normalize_target=normalize
        ).collate(samples)

    # Both the original graph and the GIN input must yield a loop-free GW cost.
    for variant in ("gw", "hot"):
        batch = batches[variant]
        model = models[variant]
        data = model.pack_pair(batch, 0, batch.graph_1[0], batch.graph_2[0])
        solver = GEDGW(data)
        torch.testing.assert_close(solver.cost1.diag(), torch.zeros(4))
        torch.testing.assert_close(solver.cost2.diag(), torch.zeros(4))
        assert solver.cost1[0, 1] == solver.cost2[0, 1] == 4
        assert solver.cost1[3].count_nonzero() == 0

    # Make IOT win on the different-size pairs and GW on the identical pair.
    with torch.no_grad():
        for parameter in models["iot"].module.parameters():
            parameter.zero_()
        models["iot"].module.scoring_layer.bias.fill_(-2.0)
        models["hot"].module.load_state_dict(models["iot"].module.state_dict())
        outputs = {v: model.get_outputs(batches[v]) for v, model in models.items()}
        results = {v: model.evaluation_step(batches[v]) for v, model in models.items()}
        for variant, model in models.items():
            torch.testing.assert_close(model.predict(batches[variant]), results[variant]["predictions"])

    raw_iot = results["iot"]["raw_predictions"]
    raw_gw = results["gw"]["raw_predictions"]
    assert (raw_gw < raw_iot).tolist() == [False, False, True]
    torch.testing.assert_close(outputs["hot"]["mapping"][:2], outputs["iot"]["mapping"][:2])
    torch.testing.assert_close(outputs["hot"]["mapping"][2], outputs["gw"]["mapping"][2])
    torch.testing.assert_close(results["hot"]["raw_predictions"], torch.minimum(raw_iot, raw_gw))
    for variant, result in results.items():
        scale = torch.tensor([7., 7., 5.]) if normalize else 1.
        torch.testing.assert_close(result["predictions"], result["raw_predictions"] / scale)
        torch.testing.assert_close(result["targets"], torch.tensor([2., 2., 0.]) / scale)


@pytest.mark.parametrize("stored, requested", [("iot", "hot"), ("hot", "iot")])
def test_iot_and_hot_share_checkpoint_weights(tmp_path, stored, requested):
    model = GEDIOTModel(dict(input_dim=1, variant=stored))
    path = tmp_path / f"{stored}.pt"
    torch.save({"model_config": model.config, "adapter_config": {"variant": stored},
                "model_state_dict": model.module.state_dict()}, path)

    def load(variant):
        return load_model_config_data(project_root(), "gediot", "tu_MUTAG",
                                      checkpoint=str(path), explicit_variant=variant)

    assert load(None)["variant"] == stored
    restored = GEDIOTModel(load(requested))
    assert restored.variant == requested
    restored.module.load_state_dict(torch.load(path, weights_only=False)["model_state_dict"])
    with pytest.raises(ValueError, match="checkpoint"):
        load("gw")
