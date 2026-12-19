import random
from copy import copy
from typing import Any, Sequence

import torch
from torch_geometric.data import Batch

from gscbench.core.adapter import ModelDataAdapter
from gscbench.core.dataset import GraphPair, swap_mapping_orientation
from gscbench.models.gelato.src.subproblem import build_subproblem


class GelatoBatch:
    def __init__(
        self,
        instances: Any,
        targets: torch.Tensor,
        raw_targets: torch.Tensor,
        avg_v: torch.Tensor,
        graph_1: Any,
        graph_2: Any,
    ) -> None:
        self.instances = instances
        self.targets = targets
        self.raw_targets = raw_targets
        self.avg_v = avg_v
        self.graph_1 = graph_1
        self.graph_2 = graph_2


class GelatoDataAdapter(ModelDataAdapter[GelatoBatch]):
    def __init__(
        self,
        input_dim: int,
        target_mode: str = "ged",
        normalize_target: bool = False,
    ) -> None:
        self.input_dim = input_dim
        self.target_mode = str(target_mode).lower()
        self.normalize_target = bool(normalize_target)

    def collate(self, samples: Sequence[GraphPair]) -> GelatoBatch:
        instances = []
        targets = []
        raw_targets = []
        avg_v = []
        graph_1_list = []
        graph_2_list = []

        for sample in samples:
            graph_1 = copy(sample.graph_1)
            graph_2 = copy(sample.graph_2)
            self.ensure_node_features(graph_1)
            self.ensure_node_features(graph_2)
            self.ensure_edge_attr(graph_1)
            self.ensure_edge_attr(graph_2)

            swapped = graph_1.num_nodes > graph_2.num_nodes
            if swapped:
                graph_1, graph_2 = graph_2, graph_1

            # Trainer.evaluate runs under no_grad and only uses the original graphs.
            mappings = sample.metadata.get("gt_mappings")
            if torch.is_grad_enabled() and mappings:
                mapping = random.choice(mappings)
                if swapped:
                    mapping = swap_mapping_orientation(
                        mapping, num_nodes_1=graph_2.num_nodes, num_nodes_2=graph_1.num_nodes,
                    )
                instances.append(self.build_training_sample(graph_1, graph_2, mapping))

            graph_1_list.append(graph_1)
            graph_2_list.append(graph_2)
            targets.append(
                self.get_objective_value(
                    sample,
                    self.target_mode,
                    normalize_target=self.normalize_target,
                )
            )
            raw_targets.append(self.get_raw_objective_value(sample, self.target_mode))
            avg_v.append(max(1.0, (graph_1.num_nodes + graph_2.num_nodes) / 2.0))

        return GelatoBatch(
            instances=Batch.from_data_list(instances) if instances else None,
            targets=torch.tensor(targets, dtype=torch.float32),
            raw_targets=torch.tensor(raw_targets, dtype=torch.float32),
            avg_v=torch.tensor(avg_v, dtype=torch.float32),
            graph_1=Batch.from_data_list(graph_1_list),
            graph_2=Batch.from_data_list(graph_2_list),
        )

    @staticmethod
    def build_training_sample(graph_1, graph_2, mapping):
        mapping = torch.as_tensor(mapping, dtype=torch.long)
        if mapping.shape != (graph_1.num_nodes,) or (mapping >= graph_2.num_nodes).any():
            raise ValueError("Invalid Gelato mapping for the ordered graph pair.")
        valid = torch.where(mapping >= 0)[0].tolist()
        if not valid:
            raise ValueError("Gelato requires at least one matched node per supervised pair.")

        # Sample online within the benchmark pair budget. GELATO uses one empty
        # matching and 39 partial matchings with uniformly sampled nonzero sizes.
        size = 0
        if len(valid) > 1 and random.randrange(40) != 0:
            size = random.randint(1, len(valid) - 1)
        partial = torch.tensor(sorted(random.sample(valid, size)), dtype=torch.long)
        return build_subproblem(graph_1, graph_2, mapping, partial)

    @staticmethod
    def ensure_edge_attr(graph) -> None:
        edge_attr = getattr(graph, "edge_attr", None)
        if edge_attr is not None:
            if edge_attr.dim() == 1:
                graph.edge_attr = edge_attr.unsqueeze(-1).float()
            else:
                graph.edge_attr = edge_attr.float()
            return
        edge_x = getattr(graph, "edge_x", None)
        if edge_x is not None:
            if edge_x.dim() == 1:
                graph.edge_attr = edge_x.unsqueeze(-1).float()
            else:
                graph.edge_attr = edge_x.float()
            return
        num_edges = int(graph.edge_index.size(1))
        graph.edge_attr = torch.ones((num_edges, 1), dtype=torch.float32)
