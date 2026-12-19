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


def _feature_hash(features):
    # Use GELATO's periodic 57-bit weights for node and edge features.
    shifts = torch.arange(features.size(1) - 1, -1, -1, device=features.device) % 57
    return (features.long() << shifts).sum(dim=1) % 1_000_000_007


def _mix(values):
    return (values ^ (values >> 16)) * 0x119DE1F3


def _wl_colors(x, edge_index, edge_attr):
    # Follow BorgwardtLab/Gelato src/wl.py (WeisfeilerLeman.run).
    src, dst = edge_index
    colors = _feature_hash(x)
    edges = _mix(_feature_hash(edge_attr))
    for _ in range(5):
        messages = _mix(colors[src] + edges)
        signatures = torch.zeros_like(colors).scatter_add_(0, dst, messages)
        colors = colors + _mix(signatures)
    return colors


def _walk_features(x, edge_index):
    # GELATO augments the initial colors with closed walk counts of lengths 1..6.
    adjacency = x.new_zeros((len(x), len(x)))
    adjacency[edge_index[0], edge_index[1]] = 1
    power = adjacency
    walks = [power.diagonal()]
    for _ in range(5):
        power = power @ adjacency
        walks.append(power.diagonal())

    return torch.cat((x, torch.stack(walks, dim=1)), dim=1)


def build_subproblem(source, target, mapping, partial_sources):
    n, m = source.num_nodes, target.num_nodes
    dummy = source.x.new_zeros((1, source.x.size(1)))
    x = torch.cat((source.x, target.x, dummy))
    indicators = x.new_zeros((n + m + 1, 2))
    indicators[:n, 0] = 1
    indicators[n:n + m, 1] = 1
    x = torch.cat((x, indicators), dim=1)

    # A deletion (-1) has no matching edge and cannot provide a positive link.
    valid = (mapping >= 0) & (mapping < m)
    partial_sources = partial_sources[valid[partial_sources]]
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
    left = torch.where(unmatched[:n] & valid)[0]
    if not left.numel():
        raise ValueError("Gelato requires an unassigned positive link.")
    right = torch.where(unmatched[n:n + m])[0] + n
    positives = torch.stack((left, mapping[left] + n))
    colors = _wl_colors(_walk_features(x, edge_index), edge_index, edge_attr)
    classes = colors[left, None] + colors[right]
    positive_classes = colors[left] + colors[positives[1]]
    i, j = torch.where(~torch.isin(classes, positive_classes))
    negatives = torch.stack((left[i], right[j]))
    links = torch.cat((positives, negatives), dim=1)
    labels = x.new_zeros(links.size(1))
    labels[:len(left)] = 1
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, edge_label_index=links, edge_label=labels)
