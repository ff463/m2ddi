from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class M2DDIConfig:
    drug_embedding_dim: int = 256
    hidden_dim: int = 128
    query_dim: int = 256
    atc_dim: int = 128
    num_atc_tokens: int = 4096
    atc_levels: int = 5
    relation_dim: int = 128
    relation_input_dim: int = 1024
    num_relation_types: int = 32
    num_structural_experts: int = 4
    num_functional_experts: int = 4
    num_relational_experts: int = 1
    top_k: int = 5
    relation_layers: int = 3
    dropout: float = 0.3
    balancing_step: float = 1e-3
    num_labels: int = 86

    @property
    def num_experts(self) -> int:
        return (
            self.num_structural_experts
            + self.num_functional_experts
            + self.num_relational_experts
        )


class TwoLayerMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class HierarchicalATCEncoder(nn.Module):
    """Equations (2)-(3): concatenate level embeddings, project, then mean-pool codes."""

    def __init__(self, cfg: M2DDIConfig) -> None:
        super().__init__()
        self.levels = cfg.atc_levels
        self.atc_dim = cfg.atc_dim
        self.embedding = nn.Embedding(cfg.num_atc_tokens, cfg.atc_dim)
        self.projection = nn.Linear(cfg.atc_levels * cfg.atc_dim, cfg.atc_dim)
        self.missing = nn.Parameter(torch.empty(cfg.atc_dim))
        nn.init.normal_(self.missing, std=cfg.atc_dim**-0.5)

    def _encode_drug(self, codes: Tensor) -> Tensor:
        # codes: [B, C, levels], with -1 for padding or a fully missing ATC assignment.
        valid_codes = codes.ge(0).all(dim=-1)
        embedded = self.embedding(codes.clamp_min(0)).flatten(start_dim=-2)
        code_features = self.projection(embedded)
        count = valid_codes.sum(dim=1, keepdim=True)
        pooled = (code_features * valid_codes.unsqueeze(-1)).sum(dim=1) / count.clamp_min(1)
        return torch.where(count.gt(0), pooled, self.missing.unsqueeze(0))

    def forward(self, atc_codes: Tensor) -> Tensor:
        if atc_codes.ndim != 4 or atc_codes.shape[1] != 2 or atc_codes.shape[-1] != self.levels:
            raise ValueError("atc_codes must have shape [batch, 2, max_codes, atc_levels]")
        return torch.cat([self._encode_drug(atc_codes[:, 0]), self._encode_drug(atc_codes[:, 1])], dim=-1)


class FlowRelationalExpert(nn.Module):
    """Bidirectional, pair-conditioned flow GNN following paper Algorithm 2.

    Graphs are represented as padded tensors. ``edge_index`` has shape [B, 2, E],
    ``edge_type`` and ``edge_mask`` have shape [B, E]. ``endpoint_features`` contains
    the two 1024-d Morgan fingerprints used by EmerGNN. Source and target are local
    node indices within each graph.
    """

    def __init__(self, cfg: M2DDIConfig) -> None:
        super().__init__()
        d = cfg.relation_dim
        self.layers = cfg.relation_layers
        self.endpoint_projection = nn.Linear(cfg.relation_input_dim, d)
        self.relation_embeddings = nn.ModuleList(
            [nn.Embedding(cfg.num_relation_types, d) for _ in range(self.layers)]
        )
        self.attention = nn.ModuleList([nn.Linear(2 * d, cfg.num_relation_types) for _ in range(self.layers)])
        self.transforms = nn.ModuleList([nn.Linear(d, d) for _ in range(self.layers)])
        self.output = nn.Linear(2 * d, cfg.hidden_dim)

    def _flow(
        self,
        endpoint_features: Tensor,
        num_nodes: int,
        edge_index: Tensor,
        edge_type: Tensor,
        edge_mask: Tensor,
        start: Tensor,
        query: Tensor,
        reverse: bool,
    ) -> Tensor:
        batch, _, dim = endpoint_features.shape
        state = endpoint_features.new_zeros(batch, num_nodes, dim)
        state[torch.arange(batch, device=state.device), start] = endpoint_features[:, 0 if not reverse else 1]
        batch_index = torch.arange(batch, device=state.device).unsqueeze(1)
        src = edge_index[:, 1 if reverse else 0]
        dst = edge_index[:, 0 if reverse else 1]

        for layer in range(self.layers):
            relation = self.relation_embeddings[layer](edge_type.clamp_min(0))
            relation_weight = torch.sigmoid(self.attention[layer](query)).gather(1, edge_type.clamp_min(0))
            message = state[batch_index, src] * relation
            message = message * relation_weight.unsqueeze(-1) * edge_mask.unsqueeze(-1)
            aggregated = state.new_zeros(batch, num_nodes, dim)
            aggregated.scatter_add_(1, dst.unsqueeze(-1).expand_as(message), message)
            state = torch.relu(self.transforms[layer](aggregated))
        return state

    def forward(
        self,
        endpoint_features: Tensor,
        edge_index: Tensor,
        edge_type: Tensor,
        edge_mask: Tensor,
        source: Tensor,
        target: Tensor,
    ) -> Tensor:
        endpoint_features = self.endpoint_projection(endpoint_features)
        batch_index = torch.arange(endpoint_features.shape[0], device=endpoint_features.device)
        query = torch.cat([endpoint_features[:, 0], endpoint_features[:, 1]], dim=-1)
        num_nodes = int(torch.maximum(source.max(), target.max()).item()) + 1
        if edge_index.numel():
            num_nodes = max(num_nodes, int(edge_index.max().item()) + 1)
        forward = self._flow(
            endpoint_features, num_nodes, edge_index, edge_type, edge_mask, source, query, reverse=False
        )
        backward = self._flow(
            endpoint_features, num_nodes, edge_index, edge_type, edge_mask, target, query, reverse=True
        )
        return self.output(torch.cat([forward[batch_index, target], backward[batch_index, source]], dim=-1))


class DualPathGate(nn.Module):
    def __init__(self, cfg: M2DDIConfig) -> None:
        super().__init__()
        pair_dim = 4 * cfg.drug_embedding_dim
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.balancing_step = cfg.balancing_step
        # The paper leaves d_query ambiguous; an explicit projection makes Eq. (1) well-defined.
        self.query_projection = nn.Linear(pair_dim, cfg.query_dim)
        self.expert_embeddings = nn.Parameter(torch.empty(cfg.num_experts, cfg.query_dim))
        nn.init.normal_(self.expert_embeddings, std=cfg.query_dim**-0.5)
        self.feature_mixing = nn.Linear(cfg.num_experts, cfg.num_experts, bias=False)
        self.atc_score = nn.Linear(2 * cfg.atc_dim, cfg.num_experts)
        self.route = nn.Linear(2 * cfg.num_experts, cfg.num_experts)
        self.register_buffer("balancing_bias", torch.zeros(cfg.num_experts))

    def forward(self, pair_features: Tensor, atc_pair: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        query = self.query_projection(pair_features)
        feature_scores = self.feature_mixing(query @ self.expert_embeddings.t())
        prior_scores = self.atc_score(atc_pair)
        raw_scores = torch.sigmoid(self.route(torch.cat([feature_scores, prior_scores], dim=-1)))
        selected = torch.topk(raw_scores + self.balancing_bias, self.top_k, dim=-1).indices
        selected_scores = raw_scores.gather(1, selected)
        weights = torch.softmax(selected_scores, dim=-1)
        return raw_scores, selected, weights

    @torch.no_grad()
    def update_balancing_bias(self, selected: Tensor) -> None:
        frequency = torch.bincount(selected.flatten(), minlength=self.num_experts).float()
        frequency /= selected.numel()
        target = frequency.new_full(frequency.shape, 1.0 / self.num_experts)
        self.balancing_bias.sub_(self.balancing_step * torch.sign(frequency - target))


class M2DDI(nn.Module):
    def __init__(self, cfg: M2DDIConfig) -> None:
        super().__init__()
        if not 1 <= cfg.top_k <= cfg.num_experts:
            raise ValueError("top_k must be between 1 and num_experts")
        self.cfg = cfg
        pair_dim = 2 * cfg.drug_embedding_dim
        self.structural_experts = nn.ModuleList(
            [TwoLayerMLP(pair_dim, cfg.hidden_dim, cfg.hidden_dim, cfg.dropout) for _ in range(cfg.num_structural_experts)]
        )
        self.functional_experts = nn.ModuleList(
            [TwoLayerMLP(pair_dim, cfg.hidden_dim, cfg.hidden_dim, cfg.dropout) for _ in range(cfg.num_functional_experts)]
        )
        self.relational_experts = nn.ModuleList(
            [FlowRelationalExpert(cfg) for _ in range(cfg.num_relational_experts)]
        )
        self.gate = DualPathGate(cfg)
        self.atc_encoder = HierarchicalATCEncoder(cfg)
        self.classifier = TwoLayerMLP(cfg.hidden_dim, cfg.hidden_dim, cfg.num_labels, cfg.dropout)

    def forward(
        self,
        structural_pair: Tensor,
        functional_pair: Tensor,
        atc_codes: Tensor,
        graph: dict[str, Tensor],
        update_balance: bool = False,
    ) -> dict[str, Tensor]:
        outputs = [expert(structural_pair) for expert in self.structural_experts]
        outputs += [expert(functional_pair) for expert in self.functional_experts]
        outputs += [expert(**graph) for expert in self.relational_experts]
        expert_outputs = torch.stack(outputs, dim=1)

        pair_features = torch.cat([structural_pair, functional_pair], dim=-1)
        atc_pair = self.atc_encoder(atc_codes)
        gate_scores, selected, weights = self.gate(pair_features, atc_pair)
        gather_index = selected.unsqueeze(-1).expand(-1, -1, self.cfg.hidden_dim)
        selected_outputs = expert_outputs.gather(1, gather_index)
        fused = (weights.unsqueeze(-1) * selected_outputs).sum(dim=1)
        if self.training and update_balance:
            self.gate.update_balancing_bias(selected)
        return {
            "logits": self.classifier(fused),
            "fused": fused,
            "gate_scores": gate_scores,
            "selected_experts": selected,
            "expert_weights": weights,
        }


def ddi_loss(logits: Tensor, labels: Tensor, task: str) -> Tensor:
    if task == "multiclass":
        return nn.functional.cross_entropy(logits, labels.long())
    if task == "multilabel":
        return nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
    raise ValueError(f"Unsupported task: {task}")
