from __future__ import annotations

import torch
from torch import Tensor, nn

from .model import FlowRelationalExpert, M2DDI, M2DDIConfig, TwoLayerMLP


class BaselineBase(nn.Module):
    def result(self, logits: Tensor, representation: Tensor) -> dict[str, Tensor]:
        return {"logits": logits, "fused": representation}


class UnimodalBaseline(BaselineBase):
    def __init__(self, cfg: M2DDIConfig, modality: str) -> None:
        super().__init__()
        self.modality = modality
        if modality in {"structural", "functional"}:
            self.encoder = TwoLayerMLP(
                2 * cfg.drug_embedding_dim, cfg.hidden_dim, cfg.hidden_dim, cfg.dropout
            )
        elif modality == "relational":
            self.encoder = FlowRelationalExpert(cfg)
        else:
            raise ValueError(modality)
        self.classifier = TwoLayerMLP(
            cfg.hidden_dim, cfg.hidden_dim, cfg.num_labels, cfg.dropout
        )

    def forward(
        self,
        structural_pair: Tensor,
        functional_pair: Tensor,
        atc_codes: Tensor,
        graph: dict[str, Tensor],
        update_balance: bool = False,
    ) -> dict[str, Tensor]:
        del atc_codes, update_balance
        if self.modality == "structural":
            hidden = self.encoder(structural_pair)
        elif self.modality == "functional":
            hidden = self.encoder(functional_pair)
        else:
            hidden = self.encoder(**graph)
        return self.result(self.classifier(hidden), hidden)


class StaticFusion(BaselineBase):
    """Early fusion: concatenate every expert output, then use the shared-style MLP head."""

    def __init__(self, cfg: M2DDIConfig) -> None:
        super().__init__()
        pair_dim = 2 * cfg.drug_embedding_dim
        self.structural = nn.ModuleList(
            [TwoLayerMLP(pair_dim, cfg.hidden_dim, cfg.hidden_dim, cfg.dropout) for _ in range(cfg.num_structural_experts)]
        )
        self.functional = nn.ModuleList(
            [TwoLayerMLP(pair_dim, cfg.hidden_dim, cfg.hidden_dim, cfg.dropout) for _ in range(cfg.num_functional_experts)]
        )
        self.relational = nn.ModuleList(
            [FlowRelationalExpert(cfg) for _ in range(cfg.num_relational_experts)]
        )
        self.classifier = TwoLayerMLP(
            cfg.num_experts * cfg.hidden_dim, cfg.hidden_dim, cfg.num_labels, cfg.dropout
        )

    def forward(self, structural_pair, functional_pair, atc_codes, graph, update_balance=False):
        del atc_codes, update_balance
        outputs = [module(structural_pair) for module in self.structural]
        outputs += [module(functional_pair) for module in self.functional]
        outputs += [module(**graph) for module in self.relational]
        fused = torch.cat(outputs, dim=-1)
        return self.result(self.classifier(fused), fused)


class Ensemble(BaselineBase):
    """Late fusion: independent modality logits followed by the paper's final linear layer."""

    def __init__(self, cfg: M2DDIConfig) -> None:
        super().__init__()
        pair_dim = 2 * cfg.drug_embedding_dim
        self.structural = TwoLayerMLP(pair_dim, cfg.hidden_dim, cfg.num_labels, cfg.dropout)
        self.functional = TwoLayerMLP(pair_dim, cfg.hidden_dim, cfg.num_labels, cfg.dropout)
        self.relational_encoder = FlowRelationalExpert(cfg)
        self.relational = nn.Linear(cfg.hidden_dim, cfg.num_labels)
        self.final = nn.Linear(3 * cfg.num_labels, cfg.num_labels)

    def forward(self, structural_pair, functional_pair, atc_codes, graph, update_balance=False):
        del atc_codes, update_balance
        logits = torch.cat(
            [
                self.structural(structural_pair),
                self.functional(functional_pair),
                self.relational(self.relational_encoder(**graph)),
            ],
            dim=-1,
        )
        return self.result(self.final(logits), logits)


def build_model(name: str, cfg: M2DDIConfig) -> nn.Module:
    if name == "m2ddi":
        return M2DDI(cfg)
    if name in {"structural", "functional", "relational"}:
        return UnimodalBaseline(cfg, name)
    if name == "static_fusion":
        return StaticFusion(cfg)
    if name == "ensemble":
        return Ensemble(cfg)
    raise ValueError(f"Unknown model: {name}")
