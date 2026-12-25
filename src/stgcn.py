import torch
from torch import nn

NUM_JOINTS = 17
# COCO 관절의 뼈 연결
EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6),  # 얼굴, 얼굴-어깨
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # 어깨, 팔
    (5, 11), (6, 12), (11, 12),  # 몸통
    (11, 13), (13, 15), (12, 14), (14, 16),  # 다리
]
CENTER = [11, 12]  # 정규화 원점과 같은 엉덩이


def build_adjacency() -> torch.Tensor:
    """이웃을 (중심에서 같은 거리·자기 자신, 더 가까운 쪽, 더 먼 쪽)으로 나눈 인접 행렬 (3, J, J)."""
    adj = torch.eye(NUM_JOINTS)
    for i, j in EDGES:
        adj[i, j] = adj[j, i] = 1

    dist = torch.full((NUM_JOINTS,), -1)
    dist[CENTER] = 0
    while (dist < 0).any():
        reached = adj[dist >= 0].any(0) & (dist < 0)
        dist[reached] = dist.max() + 1

    norm = adj / adj.sum(1, keepdim=True)
    diff = dist[None, :] - dist[:, None]  # [i, j]: 이웃 j가 i보다 얼마나 먼가
    return torch.stack([norm * (diff == 0), norm * (diff < 0), norm * (diff > 0)])


class STGCNBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, adj: torch.Tensor):
        super().__init__()
        self.register_buffer("adj", adj)
        self.edge_weight = nn.Parameter(torch.ones_like(adj))  # 연결마다 학습되는 중요도
        self.spatial = nn.Conv2d(c_in, c_out * len(adj), 1)
        self.temporal = nn.Sequential(
            nn.BatchNorm2d(c_out),
            nn.ReLU(),
            nn.Conv2d(c_out, c_out, (5, 1), padding=(2, 0)),
            nn.BatchNorm2d(c_out),
        )
        self.residual = nn.Identity() if c_in == c_out else nn.Conv2d(c_in, c_out, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (N, C, T, J)
        n, _, t, j = x.shape
        h = self.spatial(x).view(n, len(self.adj), -1, t, j)
        h = torch.einsum("nkctj,kij->ncti", h, self.adj * self.edge_weight)
        return torch.relu(self.temporal(h) + self.residual(x))


class STGCN(nn.Module):
    """CNN1D와 같은 입력 (N, 35, T)를 받는 작은 ST-GCN."""

    def __init__(self, num_classes: int, hidden: int = 32):
        super().__init__()
        adj = build_adjacency()
        self.input_norm = nn.BatchNorm1d(NUM_JOINTS * 2)
        self.blocks = nn.ModuleList(STGCNBlock(c, hidden, adj) for c in (2, hidden, hidden))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, _, t = x.shape
        mask = x[:, -1:, :, None]  # (N, 1, T, 1)
        h = self.input_norm(x[:, :-1]).view(n, NUM_JOINTS, 2, t).permute(0, 2, 3, 1)
        for block in self.blocks:
            h = block(h) * mask
        return self.head(h.mean(-1).sum(-1) / mask.sum((2, 3)))  # 관절 평균, 유효 프레임 평균
