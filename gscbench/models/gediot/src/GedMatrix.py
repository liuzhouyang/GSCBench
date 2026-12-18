import torch


class CostMatrixModule(torch.nn.Module):
    def __init__(self, d):
        super(CostMatrixModule, self).__init__()
        self.d = d
        self.init_weight_matrix()

    def init_weight_matrix(self):
        self.weight_matrix = torch.nn.Parameter(torch.Tensor(self.d, self.d))
        torch.nn.init.xavier_uniform_(self.weight_matrix)

    def forward(self, embedding_1, embedding_2):
        n1, d1 = embedding_1.shape
        n2, d2 = embedding_2.shape
        assert d1 == self.d == d2
        matrix = torch.matmul(embedding_1, self.weight_matrix)
        matrix = torch.matmul(matrix, embedding_2.t())
        return matrix
