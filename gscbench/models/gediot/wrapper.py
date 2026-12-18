from types import SimpleNamespace
from typing import Any

import torch
from torch_geometric.data import Batch
from torch_geometric.utils import to_dense_adj

from gscbench.core.losses import fixed_mapping_loss
from gscbench.core.model import Model
from gscbench.core.objective import get_objective_settings
from gscbench.models.gediot.adapter import GEDIOTBatch
from gscbench.models.gediot.src import GEDGW, GEDIOT


class GEDGWModule(torch.nn.Module):
    """The trainer constructs an optimizer even for evaluation-only models."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy_parameter = torch.nn.Parameter(torch.zeros(()))


class GEDIOTModel(Model):
    @classmethod
    def prepare_checkpoint_config(cls, config, *, explicit_variant):
        # IOT and HOT share a network. GW has no learned weights.
        requested = explicit_variant.lower()
        stored = str(config.get("variant", "iot")).lower()
        if requested != stored and {requested, stored} != {"iot", "hot"}:
            raise ValueError(f"Cannot load a {stored} checkpoint as {requested}.")
        return {**config, "variant": requested}

    def __init__(self, config: dict[str, Any]) -> None:
        variant = str(config.get("variant", "iot")).lower()
        if variant not in {"iot", "hot", "gw"}:
            raise ValueError(f"Unknown GEDIOT variant '{variant}'.")
        super().__init__(name=f"GED{variant.upper()}")
        self.variant = variant
        self.config = self.load_config(config, variant=variant)
        self.target_mode, self.normalize_target = get_objective_settings(
            self.config["target_mode"],
            self.config["normalize_target"],
        )
        if variant == "gw":
            self.module = GEDGWModule()
            self.requires_training = False
            return
        if self.config["matching_loss"] not in {"fixed_mapping", "none"}:
            raise ValueError("GEDIOT and GEDHOT require fixed_mapping or none for matching_loss.")
        self.module = GEDIOT(SimpleNamespace(**self.config), int(self.config["input_dim"]))

    @staticmethod
    def pack_pair(batch: GEDIOTBatch, batch_index: int, graph_1: Any, graph_2: Any) -> dict[str, Any]:
        return {
            "edge_index_1": graph_1.edge_index,
            "edge_index_2": graph_2.edge_index,
            "features_1": graph_1.x,
            "features_2": graph_2.x,
            "upper_bounds": batch.upper_bounds[batch_index : batch_index + 1],
        }

    def get_outputs(self, batch: GEDIOTBatch) -> dict[str, torch.Tensor]:
        graphs_1 = batch.graph_1.to_data_list()
        graphs_2 = batch.graph_2.to_data_list()
        if self.variant == "gw":
            return self.get_gw_outputs(batch, graphs_1, graphs_2)

        iot = self.get_iot_outputs(batch, graphs_1, graphs_2)
        if self.variant == "iot":
            return iot

        gw = self.get_gw_outputs(batch, graphs_1, graphs_2)
        use_gw = gw["predicted_ged"] < iot["predicted_ged"]
        predicted_ged = torch.minimum(iot["predicted_ged"], gw["predicted_ged"])
        return {
            "score": predicted_ged / batch.upper_bounds,
            "predicted_ged": predicted_ged,
            "mapping": torch.where(use_gw[:, None, None], gw["mapping"], iot["mapping"]),
        }

    def get_gw_outputs(self, batch: GEDIOTBatch, graphs_1, graphs_2) -> dict[str, torch.Tensor]:
        predicted_ged = torch.empty_like(batch.raw_targets)
        mappings = torch.zeros_like(batch.matching_targets)
        for batch_index, (graph_1, graph_2) in enumerate(zip(graphs_1, graphs_2)):
            pair = self.pack_pair(batch, batch_index, graph_1, graph_2)
            mapping, distance = GEDGW(pair).process()
            predicted_ged[batch_index] = distance
            mappings[batch_index, :graph_1.num_nodes, :graph_2.num_nodes] = mapping
        return {
            "score": predicted_ged / batch.upper_bounds,
            "predicted_ged": predicted_ged,
            "mapping": mappings,
        }

    def get_iot_outputs(self, batch: GEDIOTBatch, graphs_1, graphs_2) -> dict[str, torch.Tensor]:
        """Vectorize equal-size pairs during evaluation and restore the input order."""
        groups: dict[tuple[int, int], list[int]] = {}
        for batch_index, (graph_1, graph_2) in enumerate(zip(graphs_1, graphs_2)):
            shape = (graph_1.num_nodes, graph_2.num_nodes)
            groups.setdefault(shape, []).append(batch_index)

        scores = torch.empty_like(batch.targets)
        predicted_ged = torch.empty_like(batch.raw_targets)
        mappings = torch.zeros_like(batch.matching_targets)
        for (n1, n2), indices in groups.items():
            # Bound the two dense adjacency tensors to 32 MiB in float32.
            use_dense = (
                not self.module.training
                and len(indices) >= 2
                and 1 < n1 <= n2 <= 256
                and len(indices) * (n1 * n1 + n2 * n2) <= 8 * 1024 * 1024
            )
            if not use_dense:
                for batch_index in indices:
                    pair = self.pack_pair(batch, batch_index, graphs_1[batch_index], graphs_2[batch_index])
                    score, distance, mapping = self.module(pair)
                    scores[batch_index] = score.view(())
                    predicted_ged[batch_index] = distance.view(())
                    mappings[batch_index, :n1, :n2] = mapping
                continue

            index_tensor = torch.tensor(indices, device=batch.targets.device, dtype=torch.long)
            graph_1 = Batch.from_data_list([graphs_1[index] for index in indices])
            graph_2 = Batch.from_data_list([graphs_2[index] for index in indices])
            group_data = {
                "features_1": graph_1.x.reshape(len(indices), n1, -1),
                "features_2": graph_2.x.reshape(len(indices), n2, -1),
                "adjacency_1": to_dense_adj(graph_1.edge_index, graph_1.batch, max_num_nodes=n1),
                "adjacency_2": to_dense_adj(graph_2.edge_index, graph_2.batch, max_num_nodes=n2),
                "upper_bounds": batch.upper_bounds.index_select(0, index_tensor),
            }
            group_scores, group_ged, group_mapping = self.module.forward_batch(group_data)
            scores.index_copy_(0, index_tensor, group_scores)
            predicted_ged.index_copy_(0, index_tensor, group_ged)
            mappings[index_tensor, :n1, :n2] = group_mapping
        return {"score": scores, "predicted_ged": predicted_ged, "mapping": mappings}

    def get_predictions(self, batch: GEDIOTBatch, outputs: Any) -> torch.Tensor:
        return outputs["score" if self.normalize_target else "predicted_ged"].view(-1)

    def get_raw_predictions(self, batch: GEDIOTBatch, outputs: Any) -> torch.Tensor:
        return outputs["predicted_ged"].view(-1)

    def training_step(self, batch: GEDIOTBatch, *, compute_loss) -> dict[str, Any]:
        if self.variant == "gw":
            raise RuntimeError("GEDGW is evaluation-only.")

        # Interleave dropout and negative sampling in the reference pair order.
        scores, distances, matching_losses = [], [], []
        matching_loss_weight = float(self.config["matching_loss_weight"])
        use_matching = matching_loss_weight > 0 and self.config["matching_loss"] != "none"
        pairs = zip(batch.graph_1.to_data_list(), batch.graph_2.to_data_list())
        for batch_index, (graph_1, graph_2) in enumerate(pairs):
            pair = self.pack_pair(batch, batch_index, graph_1, graph_2)
            score, distance, mapping = self.module(pair)
            scores.append(score.view(-1))
            distances.append(distance.view(-1))
            if use_matching and batch.has_gt_mappings[batch_index]:
                target = batch.matching_targets[batch_index, :graph_1.num_nodes, :graph_2.num_nodes]
                matching_losses.append(fixed_mapping_loss(mapping, target))

        outputs = {"score": torch.cat(scores), "predicted_ged": torch.cat(distances)}
        train_targets = batch.raw_targets / batch.upper_bounds
        value_loss = compute_loss(outputs["score"], train_targets, loss_name=self.config["value_loss"])
        loss = float(self.config["value_loss_weight"]) * value_loss
        if matching_losses:
            loss = loss + matching_loss_weight * torch.stack(matching_losses).mean()
        return {
            "loss": loss,
            "predictions": self.get_predictions(batch, outputs),
            "targets": batch.targets,
        }
