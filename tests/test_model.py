import torch

from m2ddi.model import M2DDI, M2DDIConfig, ddi_loss
from m2ddi.smoke import synthetic_batch
from m2ddi.baselines import build_model


def test_forward_backward_and_routing() -> None:
    cfg = M2DDIConfig(num_labels=8, dropout=0.0)
    model = M2DDI(cfg).train()
    result = model(**synthetic_batch(cfg, batch_size=3), update_balance=True)
    assert result["logits"].shape == (3, 8)
    assert result["selected_experts"].shape == (3, cfg.top_k)
    torch.testing.assert_close(result["expert_weights"].sum(dim=1), torch.ones(3))
    loss = ddi_loss(result["logits"], torch.tensor([0, 1, 2]), "multiclass")
    loss.backward()
    assert model.gate.expert_embeddings.grad is not None


def test_multilabel_loss() -> None:
    logits = torch.randn(2, 5, requires_grad=True)
    labels = torch.randint(2, (2, 5)).float()
    loss = ddi_loss(logits, labels, "multilabel")
    loss.backward()
    assert torch.isfinite(loss)


def test_all_baselines_share_the_tensor_contract() -> None:
    cfg = M2DDIConfig(num_labels=8, dropout=0.0)
    batch = synthetic_batch(cfg, batch_size=2)
    for name in ("static_fusion", "ensemble", "structural", "functional", "relational"):
        result = build_model(name, cfg)(**batch)
        assert result["logits"].shape == (2, 8)
