import random
from copy import copy
from functools import cached_property, partial
from typing import Any, Callable, Optional, Sequence

import torch
from torch_geometric.data import Batch

from gscbench.core.adapter import ModelDataAdapter
from gscbench.core.dataset import GraphPair, swap_mapping_orientation
from gscbench.models.gelato.src.subproblem import build_subproblem


class GelatoBatch:
    def __init__(
        self,
        build_instances: Callable[[], Optional[Batch]],
        targets: torch.Tensor,
        raw_targets: torch.Tensor,
        avg_v: torch.Tensor,
        graph_1: Any,
        graph_2: Any,
    ) -> None:
        self._build_instances = build_instances
        self.targets = targets
        self.raw_targets = raw_targets
        self.avg_v = avg_v
        self.graph_1 = graph_1
        self.graph_2 = graph_2

    @cached_property
    def instances(self) -> Optional[Batch]:
        # Only the training step needs supervision. Sample once per batch on CPU.
        instances = self._build_instances()
        return instances.to(self.targets.device) if instances is not None else None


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
        training_pairs = []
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

            training_pairs.append((graph_1, graph_2, sample.metadata, swapped))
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
            build_instances=partial(self.build_training_instances, training_pairs),
            targets=torch.tensor(targets, dtype=torch.float32),
            raw_targets=torch.tensor(raw_targets, dtype=torch.float32),
            avg_v=torch.tensor(avg_v, dtype=torch.float32),
            graph_1=Batch.from_data_list(graph_1_list),
            graph_2=Batch.from_data_list(graph_2_list),
        )

    def build_training_instances(self, pairs) -> Optional[Batch]:
        instances = []
        for source, target, metadata, swapped in pairs:
            mappings = metadata.get("gt_mappings", [])
            if swapped:
                mappings = [
                    swap_mapping_orientation(mapping, num_nodes_1=target.num_nodes, num_nodes_2=source.num_nodes)
                    for mapping in mappings
                ]
            usable = [mapping for mapping in mappings if any(0 <= v < target.num_nodes for v in mapping)]
            if usable:
                instances.append(self.build_training_sample(source, target, random.choice(usable)))
        return Batch.from_data_list(instances) if instances else None

    @staticmethod
    def build_training_sample(source, target, mapping):
        mapping = torch.as_tensor(mapping, dtype=torch.long)
        n = source.num_nodes
        if mapping.shape != (n,) or (mapping >= target.num_nodes).any():
            raise ValueError("Invalid Gelato mapping for the ordered graph pair.")

        # Draw one subproblem per graph pair, uniformly over partial matching sizes.
        size = random.randint(0, n - 1)
        selected = set(random.sample(range(n), k=size))
        valid = torch.where(mapping >= 0)[0].tolist()
        if not valid:
            raise ValueError("Gelato requires at least one matched node per supervised pair.")
        if selected.issuperset(valid):
            # Swap out a matched node for a deletion to leave a positive link.
            remaining = [u for u in range(n) if u not in selected]
            selected.remove(random.choice(valid))
            selected.add(random.choice(remaining))
        partial = torch.tensor(sorted(selected), dtype=torch.long)
        return build_subproblem(source, target, mapping, partial)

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
