import torch

from hybrid_sparse_transformer.models.gates import HeadwiseG1Gate


def test_headwise_g1_gate_shapes_and_stats():
    gate = HeadwiseG1Gate(num_heads=3, head_dim=4, bias_init=2.0)
    query = torch.randn(2, 3, 5, 4)
    attn_output = torch.randn(2, 3, 5, 4)

    gated, stats = gate(query, attn_output, return_stats=True)
    assert gated.shape == attn_output.shape
    assert {"gate_mean", "gate_std", "gate_min", "gate_max", "gate_closed_frac"} <= set(stats.keys())
    assert 0.0 <= stats["gate_mean"] <= 1.0
    assert 0.0 <= stats["gate_closed_frac"] <= 1.0
