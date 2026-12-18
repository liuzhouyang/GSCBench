from copy import copy
from typing import Any, Sequence

import torch
from torch_geometric.data import Batch
from torch_geometric.utils import add_remaining_self_loops

from gscbench.core.adapter import ModelDataAdapter
from gscbench.core.dataset import GraphPair, swap_mapping_orientation


class GEDIOTBatch:
    def __init__(
        self,
        graph_1: Any,
        graph_2: Any,
        targets: torch.Tensor,
        raw_targets: torch.Tensor,
        num_nodes_1: torch.Tensor,
        num_nodes_2: torch.Tensor,
        matching_targets: torch.Tensor,
        has_gt_mappings: torch.Tensor,
        upper_bounds: torch.Tensor,
    ) -> None:
        self.graph_1 = graph_1
        self.graph_2 = graph_2
        self.targets = targets
        self.raw_targets = raw_targets
        self.upper_bounds = upper_bounds
        self.num_nodes_1 = num_nodes_1
        self.num_nodes_2 = num_nodes_2
        self.matching_targets = matching_targets
        self.has_gt_mappings = has_gt_mappings


class GEDIOTDataAdapter(ModelDataAdapter[GEDIOTBatch]):
    def __init__(
        self,
        input_dim: int,
        target_mode: str = "ged",
        normalize_target: bool = False,
        variant: str = "iot",
    ) -> None:
        self.input_dim = input_dim
        self.target_mode = str(target_mode).lower()
        self.normalize_target = bool(normalize_target)
        self.uses_gin = variant.lower() in {"iot", "hot"}

    def _model_graph(self, graph):
        # The dataset is shared across pairs. Only the GIN inputs need self-loops.
        result = copy(graph)
        self.ensure_node_features(result)
        if self.uses_gin:
            result.edge_index, _ = add_remaining_self_loops(
                graph.edge_index, num_nodes=graph.num_nodes
            )
        return result

    def collate(self, samples: Sequence[GraphPair]) -> GEDIOTBatch:
        graph_1_list = []
        graph_2_list = []
        targets = []
        raw_targets = []
        upper_bounds = []

        # Both solvers expect the smaller graph first.
        sizes = [sample.get_num_nodes() for sample in samples]
        num_nodes_1 = [min(size) for size in sizes]
        num_nodes_2 = [max(size) for size in sizes]
        matching_targets = torch.zeros(
            (len(samples), max(num_nodes_1, default=0), max(num_nodes_2, default=0)),
            dtype=torch.float32,
        )
        has_gt_mappings = torch.zeros(len(samples), dtype=torch.bool)

        for batch_index, sample in enumerate(samples):
            graph_1, graph_2 = sample.graph_1, sample.graph_2
            source_size, target_size = sizes[batch_index]
            mappings = sample.metadata.get("gt_mappings", [])
            if source_size > target_size:
                graph_1, graph_2 = graph_2, graph_1
                mappings = [
                    swap_mapping_orientation(
                        mapping, num_nodes_1=source_size, num_nodes_2=target_size
                    )
                    for mapping in mappings
                ]

            bound = sample.get_upper_bound()
            raw = self.get_raw_objective_value(sample, self.target_mode)
            upper_bounds.append(bound)
            graph_1_list.append(self._model_graph(graph_1))
            graph_2_list.append(self._model_graph(graph_2))
            targets.append(raw / bound if self.normalize_target else raw)
            raw_targets.append(raw)

            has_gt_mappings[batch_index] = bool(mappings)
            for mapping in mappings:
                for source_index, target_index in enumerate(mapping):
                    if source_index < num_nodes_1[batch_index] and 0 <= target_index < num_nodes_2[batch_index]:
                        matching_targets[batch_index, source_index, int(target_index)] = 1.0

        return GEDIOTBatch(
            graph_1=Batch.from_data_list(graph_1_list),
            graph_2=Batch.from_data_list(graph_2_list),
            targets=torch.tensor(targets, dtype=torch.float32),
            raw_targets=torch.tensor(raw_targets, dtype=torch.float32),
            upper_bounds=torch.tensor(upper_bounds, dtype=torch.float32),
            num_nodes_1=torch.tensor(num_nodes_1, dtype=torch.long),
            num_nodes_2=torch.tensor(num_nodes_2, dtype=torch.long),
            matching_targets=matching_targets,
            has_gt_mappings=has_gt_mappings,
        )
