"""Partial matching graphs and link supervision for GELATO."""

import torch
from torch_geometric.data import Data
from torch_scatter import scatter_max


def prune_edges(edge_index, edge_attr, unmatched, matching_index):
    """Keep a matched pair active only if both endpoints have unmatched neighbors."""
    src, dst = edge_index
    active = scatter_max(unmatched[dst].long(), src, dim=0, dim_size=unmatched.numel())[0].bool()
    active |= unmatched
    left, right = matching_index
    keep_pair = active[left] & active[right]
    active[left] = keep_pair
    active[right] = keep_pair
    keep = active[src] & active[dst]
    return edge_index[:, keep], edge_attr[keep]


def _wl_colors(x, edge_index, edge_attr):
    # GELATO augments the initial colors with closed walk counts of lengths 1..6.
    adjacency = x.new_zeros((len(x), len(x)))
    adjacency[edge_index[0], edge_index[1]] = 1
    power = adjacency
    walks = [power.diagonal()]
    for _ in range(5):
        power = power @ adjacency
        walks.append(power.diagonal())

    # Intern full signatures so distinct coordinates in the 97-way encoding stay distinct.
    features = torch.cat((x, torch.stack(walks, dim=1)), dim=1)
    palette = {}
    colors = [palette.setdefault(tuple(row), len(palette)) for row in features.tolist()]
    neighbors = [[] for _ in colors]
    for (u, v), attr in zip(edge_index.t().tolist(), edge_attr.tolist()):
        neighbors[v].append((u, tuple(attr)))
    for _ in range(5):
        if len(palette) == len(colors):
            break
        previous_count = len(palette)
        palette = {}
        refined = []
        for color, adjacent in zip(colors, neighbors):
            signature = (color, tuple(sorted((colors[u], attr) for u, attr in adjacent)))
            refined.append(palette.setdefault(signature, len(palette)))
        colors = refined
        if len(palette) == previous_count:
            break
    return torch.tensor(colors, dtype=torch.long)


def build_subproblem(source, target, mapping, partial_sources):
    n, m = source.num_nodes, target.num_nodes
    dummy = source.x.new_zeros((1, source.x.size(1)))
    x = torch.cat((source.x, target.x, dummy))
    indicators = x.new_zeros((n + m + 1, 2))
    indicators[:n, 0] = 1
    indicators[n:n + m, 1] = 1
    x = torch.cat((x, indicators), dim=1)

    matched = torch.stack((partial_sources, mapping[partial_sources] + n))
    edge_index = torch.cat((source.edge_index, target.edge_index + n, matched, matched.flip(0)), dim=1)
    attrs = torch.cat((source.edge_attr, target.edge_attr))
    edge_attr = attrs.new_zeros((edge_index.size(1), attrs.size(1) + 1))
    edge_attr[:len(attrs), :-1] = attrs
    edge_attr[len(attrs):, -1] = 1
    unmatched = torch.ones(n + m + 1, dtype=torch.bool)
    unmatched[-1] = False
    unmatched[matched] = False
    edge_index, edge_attr = prune_edges(edge_index, edge_attr, unmatched, matched)

    # Retain the annotated positives and exclude WL-equivalent links from negatives.
    left = torch.where(unmatched[:n] & (mapping >= 0))[0]
    right = torch.where(unmatched[n:n + m])[0] + n
    positives = torch.stack((left, mapping[left] + n))
    colors = _wl_colors(x, edge_index, edge_attr)
    classes = colors[left, None] * len(x) + colors[right]
    positive_classes = colors[left] * len(x) + colors[positives[1]]
    i, j = torch.where(~torch.isin(classes, positive_classes))
    negatives = torch.stack((left[i], right[j]))
    links = torch.cat((positives, negatives), dim=1)
    labels = x.new_zeros(links.size(1))
    labels[:len(left)] = 1
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, edge_label_index=links, edge_label=labels)
