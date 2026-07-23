from __future__ import annotations

import torch

from .model import M2DDI, M2DDIConfig, ddi_loss


def synthetic_batch(cfg: M2DDIConfig, batch_size: int = 4) -> dict:
    nodes, edges = 7, 10
    edge_index = torch.randint(nodes, (batch_size, 2, edges))
    return {
        "structural_pair": torch.randn(batch_size, 2 * cfg.drug_embedding_dim),
        "functional_pair": torch.randn(batch_size, 2 * cfg.drug_embedding_dim),
        "atc_codes": torch.randint(cfg.num_atc_tokens, (batch_size, 2, 2, cfg.atc_levels)),
        "graph": {
            "endpoint_features": torch.randn(batch_size, 2, cfg.relation_input_dim),
            "edge_index": edge_index,
            "edge_type": torch.randint(cfg.num_relation_types, (batch_size, edges)),
            "edge_mask": torch.ones(batch_size, edges),
            "source": torch.zeros(batch_size, dtype=torch.long),
            "target": torch.full((batch_size,), nodes - 1, dtype=torch.long),
        },
    }


def main() -> None:
    torch.manual_seed(42)
    cfg = M2DDIConfig()
    model = M2DDI(cfg).train()
    batch = synthetic_batch(cfg)
    result = model(**batch, update_balance=True)
    labels = torch.randint(cfg.num_labels, (4,))
    loss = ddi_loss(result["logits"], labels, "multiclass")
    loss.backward()
    print(f"logits={tuple(result['logits'].shape)} loss={loss.item():.4f}")
    print(f"selected_experts={result['selected_experts'].tolist()}")


if __name__ == "__main__":
    main()
