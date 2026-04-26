from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from hybrid_sparse_transformer.config import ExperimentConfig
from hybrid_sparse_transformer.models.block import TransformerBlock


class GPTLM(nn.Module):
    def __init__(self, config: ExperimentConfig) -> None:
        super().__init__()
        self.config = config
        model_config = config.model
        self.max_seq_len = model_config.max_position_embeddings or model_config.block_size

        self.token_embedding = nn.Embedding(model_config.vocab_size, model_config.n_embd)
        self.position_embedding = (
            nn.Embedding(self.max_seq_len, model_config.n_embd)
            if model_config.position_encoding == "learned"
            else None
        )
        self.drop = nn.Dropout(model_config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(model_config, config.gate) for _ in range(model_config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(model_config.n_embd, bias=model_config.bias)
        self.lm_head = nn.Linear(model_config.n_embd, model_config.vocab_size, bias=False)

        if model_config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def _use_gradient_checkpointing(
        self,
        return_aux_stats: bool,
        return_attn_weights: bool,
    ) -> bool:
        return (
            self.training
            and torch.is_grad_enabled()
            and self.config.train.gradient_checkpointing
            and not return_aux_stats
            and not return_attn_weights
        )

    def _init_weights(self, module: nn.Module) -> None:
        init_std = self.config.model.init_std
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=init_std)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_aux_stats: bool = False,
        return_attn_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, object]]:
        batch_size, seq_len = idx.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds model context limit {self.max_seq_len}")

        hidden_states = self.token_embedding(idx)
        if self.position_embedding is not None:
            positions = torch.arange(0, seq_len, device=idx.device, dtype=torch.long)
            hidden_states = hidden_states + self.position_embedding(positions)[None, :, :]
        hidden_states = self.drop(hidden_states)

        aux_by_layer: List[Dict[str, object]] = []
        use_checkpointing = self._use_gradient_checkpointing(return_aux_stats, return_attn_weights)
        for block in self.blocks:
            if use_checkpointing:
                hidden_states = checkpoint(
                    lambda states, block=block: block(
                        states,
                        return_aux_stats=False,
                        return_attn_weights=False,
                    )[0],
                    hidden_states,
                    use_reentrant=self.config.train.gradient_checkpointing_use_reentrant,
                )
                aux_by_layer.append({})
            else:
                hidden_states, block_aux = block(
                    hidden_states,
                    return_aux_stats=return_aux_stats,
                    return_attn_weights=return_attn_weights,
                )
                aux_by_layer.append(block_aux)

        hidden_states = self.ln_f(hidden_states)
        logits = self.lm_head(hidden_states)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))

        aux: Dict[str, object] = {"layers": aux_by_layer}
        return logits, loss, aux

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len :]
            logits, _, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1.0e-5)
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
