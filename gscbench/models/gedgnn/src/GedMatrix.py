import torch
import torch.nn


class GedMatrixModule(torch.nn.Module):
    def __init__(self, d, k):
        super(GedMatrixModule, self).__init__()
        self.d = d
        self.k = k
        self.init_weight_matrix()
        self.init_mlp()

    def init_weight_matrix(self):
        self.weight_matrix = torch.nn.Parameter(torch.Tensor(self.k, self.d, self.d))
        torch.nn.init.xavier_uniform_(self.weight_matrix)

    def init_mlp(self):
        k = self.k
        layers = []
        layers.append(torch.nn.Linear(k, k * 2))
        layers.append(torch.nn.ReLU())
        layers.append(torch.nn.Linear(k * 2, k))
        layers.append(torch.nn.ReLU())
        layers.append(torch.nn.Linear(k, 1))
        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, embedding_1, embedding_2):
        matrix = torch.einsum("bnd,kde,bme->bnmk", embedding_1, self.weight_matrix, embedding_2)
        matrix = self.mlp(matrix).squeeze(-1)
        return matrix
