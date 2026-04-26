import torch

from hybrid_sparse_transformer.config import ExperimentConfig
from hybrid_sparse_transformer.models.gpt import GPTLM
from hybrid_sparse_transformer.sparse.mask_init import build_exact_random_masks, collect_prunable_modules


def _make_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.model.vocab_size = 64
    config.model.block_size = 16
    config.model.n_layer = 2
    config.model.n_head = 4
    config.model.n_embd = 32
    config.model.dropout = 0.0
    config.gate.enabled = True
    config.sparse.enabled = True
    config.sparse.global_sparsity = 0.4
    config.train.micro_batch_size = 2
    return config


def test_hybrid_gpt_forward_shape():
    config = _make_config()
    model = GPTLM(config)
    idx = torch.randint(0, config.model.vocab_size, (2, 16))
    targets = torch.randint(0, config.model.vocab_size, (2, 16))

    logits, loss, aux = model(idx, targets, return_aux_stats=True, return_attn_weights=True)
    assert logits.shape == (2, 16, config.model.vocab_size)
    assert loss is not None
    assert len(aux["layers"]) == config.model.n_layer


def test_mask_builder_is_reproducible():
    config = _make_config()
    model = GPTLM(config)
    modules = collect_prunable_modules(model, config.sparse.targets)

    masks_a = build_exact_random_masks(modules, config.sparse)
    masks_b = build_exact_random_masks(modules, config.sparse)

    for name in masks_a:
        assert torch.equal(masks_a[name], masks_b[name])


def test_rope_supports_longer_eval_context_than_train_block_size():
    config = _make_config()
    config.model.position_encoding = "rope"
    config.model.block_size = 8
    config.model.max_position_embeddings = 16
    model = GPTLM(config)

    idx = torch.randint(0, config.model.vocab_size, (2, 12))
    targets = torch.randint(0, config.model.vocab_size, (2, 12))
    logits, loss, aux = model(idx, targets, return_aux_stats=True, return_attn_weights=True)

    assert logits.shape == (2, 12, config.model.vocab_size)
    assert loss is not None
    assert len(aux["layers"]) == config.model.n_layer
