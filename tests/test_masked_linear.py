import torch

from hybrid_sparse_transformer.models.masked_linear import MaskedLinear
from hybrid_sparse_transformer.sparse.mask_init import apply_masks_


def test_masked_linear_forward_and_apply_mask():
    layer = MaskedLinear(3, 2, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    mask = torch.tensor([[1, 0, 1], [0, 1, 0]], dtype=torch.bool)
    layer.set_mask(mask)
    layer.apply_mask_()

    inputs = torch.tensor([[1.0, 2.0, 3.0]])
    outputs = layer(inputs)
    expected = torch.tensor([[4.0, 2.0]])
    assert torch.allclose(outputs, expected)
    assert torch.equal(layer.weight != 0, mask)


def test_masked_weight_stays_zero_after_optimizer_step():
    layer = MaskedLinear(2, 2, bias=False)
    with torch.no_grad():
        layer.weight.fill_(1.0)
    mask = torch.tensor([[1, 0], [0, 1]], dtype=torch.bool)
    layer.set_mask(mask)
    layer.apply_mask_()

    optimizer = torch.optim.AdamW(layer.parameters(), lr=0.1, weight_decay=0.1)
    inputs = torch.tensor([[1.0, 1.0]])
    target = torch.tensor([[0.0, 0.0]])
    loss = torch.nn.functional.mse_loss(layer(inputs), target)
    loss.backward()
    optimizer.step()
    apply_masks_({"layer": layer}, optimizer=optimizer)

    assert layer.weight[0, 1].item() == 0.0
    assert layer.weight[1, 0].item() == 0.0
