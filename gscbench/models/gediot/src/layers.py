import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionModule(torch.nn.Module):
    def __init__(self, args):
        super(AttentionModule, self).__init__()
        self.args = args
        self.setup_weights()
        self.init_parameters()

    def setup_weights(self):
        self.weight_matrix = torch.nn.Parameter(
            torch.Tensor(self.args.filters_3, self.args.filters_3)
        )

    def init_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight_matrix)

    def forward(self, embedding):
        global_context = torch.mean(torch.matmul(embedding, self.weight_matrix), dim=0)
        transformed_global = torch.tanh(global_context)
        sigmoid_scores = torch.sigmoid(torch.mm(embedding, transformed_global.view(-1, 1)))
        representation = torch.mm(torch.t(embedding), sigmoid_scores)
        return representation


class TensorNetworkModule(torch.nn.Module):
    def __init__(self, args, input_dim=None):
        super(TensorNetworkModule, self).__init__()
        self.args = args
        self.input_dim = self.args.filters_3 if input_dim is None else input_dim
        self.setup_weights()
        self.init_parameters()

    def setup_weights(self):
        self.weight_matrix = torch.nn.Parameter(
            torch.Tensor(self.input_dim, self.input_dim, self.args.tensor_neurons)
        )
        self.weight_matrix_block = torch.nn.Parameter(
            torch.Tensor(self.args.tensor_neurons, 2 * self.input_dim)
        )
        self.bias = torch.nn.Parameter(torch.Tensor(self.args.tensor_neurons, 1))

    def init_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight_matrix)
        torch.nn.init.xavier_uniform_(self.weight_matrix_block)
        torch.nn.init.xavier_uniform_(self.bias)

    def forward(self, embedding_1, embedding_2):
        scoring = torch.mm(
            torch.t(embedding_1),
            self.weight_matrix.view(self.input_dim, -1),
        )
        scoring = scoring.view(self.input_dim, self.args.tensor_neurons)
        scoring = torch.mm(torch.t(scoring), embedding_2)
        combined_representation = torch.cat((embedding_1, embedding_2))
        block_scoring = torch.mm(self.weight_matrix_block, combined_representation)
        scores = torch.nn.functional.relu(scoring + block_scoring + self.bias)
        return scores


class OTLayer(nn.Module):
    def __init__(self, max_iter=5):
        super(OTLayer, self).__init__()
        self.max_iter = max_iter
        self.epsilon = torch.nn.Parameter(torch.zeros(1))

    def forward(self, cost_matrix):
        """Run log-space Sinkhorn for either a single pair or a batch of pairs."""
        kernel = -cost_matrix / (self.epsilon + 0.05)
        n1, n2 = kernel.shape[-2:]
        if n1 > n2:
            raise ValueError("The smaller graph must come first.")

        # One dummy row absorbs the mass of all unmatched columns.
        if n1 < n2:
            kernel = F.pad(kernel, (0, 0, 0, 1))
        log_rows = kernel.new_zeros(kernel.shape[:-1])
        if n1 < n2:
            log_rows[..., -1] = kernel.new_tensor(n2 - n1).log()

        log_u = torch.zeros_like(log_rows)
        for _ in range(self.max_iter):
            log_v = -torch.logsumexp(kernel + log_u.unsqueeze(-1), dim=-2)
            log_u = log_rows - torch.logsumexp(kernel + log_v.unsqueeze(-2), dim=-1)
        transport = torch.exp(log_u.unsqueeze(-1) + kernel + log_v.unsqueeze(-2))
        return transport[..., :n1, :]
