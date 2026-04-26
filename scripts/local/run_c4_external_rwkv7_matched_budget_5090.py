from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.cpp_extension as cpp_extension
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
RWKV_ROOT = Path("E:/paper_compare_repros/08_rwkv_lm/RWKV-v7/train_temp")
os.environ.setdefault("CUDA_HOME", r"D:\tools\conda-envs\pytorch-cu128\Library")
os.environ.setdefault("CUDA_PATH", os.environ["CUDA_HOME"])
os.environ.setdefault("RWKV_MY_TESTING", "x070")
os.environ.setdefault("RWKV_CTXLEN", "4096")
os.environ.setdefault("RWKV_HEAD_SIZE", "64")
os.environ.setdefault("RWKV_FLOAT_MODE", "bf16")
os.environ.setdefault("RWKV_JIT_ON", "1")
os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0+PTX"
os.environ["CUDAARCHS"] = "120"
# Force a Windows-compatible compiler version decode path for local extension builds.
cpp_extension.SUBPROCESS_DECODE_ARGS = ("mbcs", "ignore")


def _prepend_env_path(name: str, value: str) -> None:
    if not value:
        return
    entries = [entry for entry in os.environ.get(name, "").split(";") if entry]
    if value not in entries:
        os.environ[name] = ";".join([value, *entries]) if entries else value


def _bootstrap_msvc_environment() -> None:
    msvc_root = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC")
    if not msvc_root.exists():
        return
    toolsets = sorted((entry for entry in msvc_root.iterdir() if entry.is_dir()), reverse=True)
    if not toolsets:
        return
    toolset = toolsets[0]
    cl_bin = toolset / "bin" / "Hostx64" / "x64"
    msvc_include = toolset / "include"
    msvc_lib = toolset / "lib" / "x64"
    windows_kits_root = Path(r"C:\Program Files (x86)\Windows Kits\10")
    kit_include_root = windows_kits_root / "Include"
    kit_lib_root = windows_kits_root / "Lib"
    kit_versions = sorted((entry for entry in kit_include_root.iterdir() if entry.is_dir()), reverse=True) if kit_include_root.exists() else []
    if cl_bin.exists():
        _prepend_env_path("PATH", str(cl_bin))
    if msvc_include.exists():
        _prepend_env_path("INCLUDE", str(msvc_include))
    if msvc_lib.exists():
        _prepend_env_path("LIB", str(msvc_lib))
    if kit_versions:
        version = kit_versions[0].name
        for include_leaf in ("ucrt", "shared", "um", "winrt", "cppwinrt"):
            include_path = kit_include_root / version / include_leaf
            if include_path.exists():
                _prepend_env_path("INCLUDE", str(include_path))
        for lib_leaf in ("ucrt", "um"):
            lib_path = kit_lib_root / version / lib_leaf / "x64"
            if lib_path.exists():
                _prepend_env_path("LIB", str(lib_path))


_bootstrap_msvc_environment()
cpp_extension.CUDA_HOME = os.environ["CUDA_HOME"]
cuda_lib_dir = Path(os.environ["CUDA_HOME"]) / "lib"
if cuda_lib_dir.exists():
    _prepend_env_path("LIB", str(cuda_lib_dir))
cuda_bin_dir = Path(os.environ["CUDA_HOME"]) / "bin"
if cuda_bin_dir.exists():
    _prepend_env_path("PATH", str(cuda_bin_dir))
cuda_target_include = Path(os.environ["CUDA_HOME"]) / "include" / "targets" / "x64"
if cuda_target_include.exists():
    include_entries = [entry for entry in os.environ.get("INCLUDE", "").split(";") if entry]
    target_include = str(cuda_target_include)
    if target_include not in include_entries:
        include_entries.append(target_include)
        os.environ["INCLUDE"] = ";".join(include_entries)

_ORIGINAL_CPP_EXTENSION_LOAD = cpp_extension.load


def _windows_compatible_cpp_load(*args, **kwargs):
    flags = list(kwargs.get("extra_cuda_cflags") or [])
    normalized_flags: list[str] = []
    for flag in flags:
        if flag == "-Xptxas -O3":
            normalized_flags.extend(["-Xptxas", "-O3"])
        else:
            normalized_flags.append(flag)
    kwargs["extra_cuda_cflags"] = normalized_flags
    return _ORIGINAL_CPP_EXTENSION_LOAD(*args, **kwargs)


cpp_extension.load = _windows_compatible_cpp_load
for candidate in (REPO_ROOT, RWKV_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

_ORIGINAL_CWD = Path.cwd()
os.chdir(RWKV_ROOT)
from src.binidx import MMapIndexedDataset
from src.model import L2Wrap, RWKV
os.chdir(_ORIGINAL_CWD)

from scripts.local.external_causal_lm_utils import (
    benchmark_checkpoint_logits,
    build_stage_plan,
    collect_official_provenance,
    count_parameters,
    estimate_val_loss_logits,
    evaluate_synthetic_batch_logits,
    get_device,
    set_seed,
    train_stage_logits,
    write_analysis_generic,
    write_json,
)


ARCHITECTURE = "RWKV-7"
OFFICIAL_CODEBASE = "BlinkDL/RWKV-LM"
PAPER_URL = "https://arxiv.org/abs/2503.14456"
RWKV_CHUNK_LEN = 16


def resolve_identity(n_layer: int, n_embd: int) -> tuple[str, str, str]:
    slug = f"rwkv7_{n_embd}x{n_layer}"
    label = f"RWKV-7 {n_embd}x{n_layer}"
    model_id = f"{slug}_matched_budget"
    return slug, label, model_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a matched-budget RWKV-7 baseline on C4 with the same curriculum as the paper."
    )
    parser.add_argument("--output-root", default="E:/Network_Sparsity/external_retrain_rwkv7_20260415")
    parser.add_argument("--data-dir", default="E:/Network_Sparsity/data/c4_en_100m")
    parser.add_argument("--binidx-dir", default="E:/Network_Sparsity/data/c4_en_100m_rwkv_binidx")
    parser.add_argument("--tokenizer-name", default="gpt2")
    parser.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--learning-rate", type=float, default=3.0e-4)
    parser.add_argument("--min-lr", type=float, default=3.0e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--adam-eps", type=float, default=1.0e-18)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--n-layer", type=int, default=8)
    parser.add_argument("--n-embd", type=int, default=448)
    parser.add_argument("--head-size", type=int, default=64)
    parser.add_argument("--curriculum-profile", default="c4", choices=["c4", "short2048"])
    parser.add_argument("--dataset-label", default=None)
    parser.add_argument("--stop-after-stage", choices=[stage.name for stage in build_stage_plan(curriculum_profile="c4")], default=None)
    parser.add_argument("--stage256-pilot-steps", type=int, default=0)
    parser.add_argument("--param-count-only", action="store_true")
    parser.add_argument("--force-train", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    parser.add_argument(
        "--run-synthetic",
        action="store_true",
        help="Also run synthetic Passkey/Multi-needle evaluation. Disabled by default for multi-seed val-loss supplements.",
    )
    return parser.parse_args()


def build_model_config(vocab_size: int, *, n_layer: int, n_embd: int, head_size: int) -> dict[str, object]:
    dim_ffn = int((n_embd * 3.5) // 32 * 32)
    return {
        "vocab_size": vocab_size,
        "n_layer": n_layer,
        "n_embd": n_embd,
        "dim_att": n_embd,
        "dim_ffn": dim_ffn,
        "ctx_len": 4096,
        "head_size": head_size,
        "my_testing": "x070",
        "grad_cp": 0,
    }


def make_rwkv_args(config_dict: dict[str, object], args: argparse.Namespace) -> SimpleNamespace:
    rwkv_args = SimpleNamespace(
        vocab_size=int(config_dict["vocab_size"]),
        n_layer=int(config_dict["n_layer"]),
        n_embd=int(config_dict["n_embd"]),
        dim_att=int(config_dict["dim_att"]),
        dim_ffn=int(config_dict["dim_ffn"]),
        ctx_len=int(config_dict["ctx_len"]),
        head_size=int(config_dict["head_size"]),
        my_testing=str(config_dict["my_testing"]),
        grad_cp=int(config_dict["grad_cp"]),
        weight_decay=float(args.weight_decay),
        lr_init=float(args.learning_rate),
        betas=(float(args.beta1), float(args.beta2)),
        adam_eps=float(args.adam_eps),
        train_stage=2,
        load_model="",
        accelerator="CPU",
    )
    return rwkv_args


def apply_official_init(model: RWKV) -> None:
    state_dict = model.generate_init_weight()
    model.load_state_dict(state_dict)


class RWKVCausalLM(nn.Module):
    def __init__(self, config_dict: dict[str, object], args: argparse.Namespace) -> None:
        super().__init__()
        self.config_dict = dict(config_dict)
        self.args_namespace = make_rwkv_args(self.config_dict, args)
        self.model = RWKV(self.args_namespace)
        apply_official_init(self.model)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)


def build_model_from_config_factory(args: argparse.Namespace):
    def _builder(config: dict[str, object], device: torch.device) -> nn.Module:
        model = RWKVCausalLM(config, args)
        model = model.to(device)
        if args.dtype == "bfloat16":
            model = model.to(dtype=torch.bfloat16)
        elif args.dtype == "float16":
            model = model.to(dtype=torch.float16)
        return model

    return _builder


def create_optimizer(model: nn.Module, args: argparse.Namespace) -> torch.optim.Optimizer:
    inner_model = model.model if isinstance(model, RWKVCausalLM) else model
    param_dict = {name: param for name, param in inner_model.named_parameters() if param.requires_grad}

    decay_names: list[str] = []
    lr_1x_names: list[str] = []
    lr_2x_names: list[str] = []
    for name, param in param_dict.items():
        if "att.w0" in name:
            lr_2x_names.append(name)
        elif len(param.squeeze().shape) >= 2 and ".weight" in name and args.weight_decay > 0:
            decay_names.append(name)
        else:
            lr_1x_names.append(name)

    groups = [
        {
            "params": [param_dict[name] for name in sorted(lr_1x_names)],
            "weight_decay": 0.0,
            "lr_scale": 1.0,
        },
        {
            "params": [param_dict[name] for name in sorted(lr_2x_names)],
            "weight_decay": 0.0,
            "lr_scale": 2.0,
        },
    ]
    if decay_names:
        groups.append(
            {
                "params": [param_dict[name] for name in sorted(decay_names)],
                "weight_decay": args.weight_decay,
                "lr_scale": 1.0,
            }
        )
    return torch.optim.AdamW(
        groups,
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
    )


def compute_rwkv_loss(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    inner_model = model.model if isinstance(model, RWKVCausalLM) else model
    logits = inner_model(x)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), y.view(-1), reduction="mean")
    return L2Wrap.apply(loss, logits), logits


def evaluate_synthetic_batch_rwkv(
    model: nn.Module,
    device: torch.device,
    dtype_name: str,
    examples: list[object],
    autocast_enabled: bool = True,
) -> list[dict[str, object]]:
    del dtype_name
    del autocast_enabled
    sequences = torch.tensor([example.sequence_ids for example in examples], dtype=torch.long, device=device)
    idx = sequences[:, :-1]
    original_length = idx.shape[1]
    pad_tokens = (-original_length) % RWKV_CHUNK_LEN
    if pad_tokens:
        idx = F.pad(idx, (0, pad_tokens), value=0)

    with torch.inference_mode():
        logits = model(idx)
        logits = logits[:, :original_length, :]
        log_probs = torch.log_softmax(logits, dim=-1)
        predictions = logits.argmax(dim=-1)

    rows: list[dict[str, object]] = []
    for row_idx, example in enumerate(examples):
        answer_length = len(example.answer_token_ids)
        pred_start = example.answer_start - 1
        pred_end = pred_start + answer_length
        target_slice = sequences[row_idx, example.answer_start : example.answer_start + answer_length]
        pred_slice = predictions[row_idx, pred_start:pred_end]
        lp_slice = log_probs[row_idx, pred_start:pred_end]
        token_acc = float((pred_slice == target_slice).float().mean().item())
        exact_match = bool(torch.equal(pred_slice, target_slice))
        answer_nll = float((-lp_slice.gather(-1, target_slice.unsqueeze(-1)).squeeze(-1)).mean().item())
        rows.append(
            {
                "example_id": example.example_id,
                "task_name": example.task_name,
                "context_length": example.context_length,
                "depth": example.depth,
                "answer_length": answer_length,
                "exact_match": exact_match,
                "token_accuracy": token_acc,
                "answer_nll": answer_nll,
                "metadata": example.metadata,
            }
        )
    return rows


def ensure_single_doc_binidx(source_bin: Path, prefix: Path, dtype: np.dtype) -> dict[str, object]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    bin_path = prefix.with_suffix(".bin")
    idx_path = prefix.with_suffix(".idx")
    tokens = np.memmap(source_bin, dtype=dtype, mode="r")
    token_count = int(tokens.shape[0])
    if not bin_path.exists():
        shutil.copyfile(source_bin, bin_path)
    if not idx_path.exists():
        with MMapIndexedDataset.Index.writer(str(idx_path), dtype.type) as writer:
            writer.write([token_count], [0, 1])
    return {
        "source_bin": str(source_bin.resolve()),
        "prefix": str(prefix.resolve()),
        "dtype": str(dtype),
        "token_count": token_count,
    }


def prepare_rwkv_binidx(data_dir: Path, binidx_dir: Path) -> dict[str, object]:
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    dtype = np.dtype(meta["dtype"])
    train_info = ensure_single_doc_binidx(data_dir / "train.bin", binidx_dir / "train_gpt2_c4", dtype)
    val_info = ensure_single_doc_binidx(data_dir / "val.bin", binidx_dir / "val_gpt2_c4", dtype)
    return {
        "meta": meta,
        "train": train_info,
        "val": val_info,
    }


class RWKVBinidxDataModule:
    def __init__(self, prefix: Path, block_size: int) -> None:
        self.block_size = block_size
        self.dataset = MMapIndexedDataset(str(prefix))
        self.token_count = len(self.dataset._bin_buffer) // self.dataset._index._dtype_size

    def sample_batch(
        self,
        split: str,
        batch_size: int,
        device: torch.device,
        pin_memory: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del split
        max_offset = self.token_count - self.block_size - 1
        if max_offset <= 0:
            raise ValueError("Dataset is shorter than block size")
        offsets = np.random.randint(0, max_offset, size=batch_size)
        arrays = [self.dataset.get(idx=0, offset=int(offset), length=self.block_size + 1).astype(np.int64) for offset in offsets]
        batch = np.stack(arrays)
        x_tensor = torch.from_numpy(batch[:, :-1])
        y_tensor = torch.from_numpy(batch[:, 1:])
        if pin_memory and device.type == "cuda":
            x_tensor = x_tensor.pin_memory()
            y_tensor = y_tensor.pin_memory()
        return x_tensor.to(device, non_blocking=True), y_tensor.to(device, non_blocking=True)


def main() -> None:
    args = parse_args()
    slug, label, model_id = resolve_identity(args.n_layer, args.n_embd)
    default_stage_plan = build_stage_plan(curriculum_profile=args.curriculum_profile)
    stage_plan = build_stage_plan(
        curriculum_profile=args.curriculum_profile,
        stop_after_stage=args.stop_after_stage,
        pilot_stage="stage256" if args.stage256_pilot_steps > 0 else None,
        pilot_max_steps=args.stage256_pilot_steps if args.stage256_pilot_steps > 0 else None,
    )
    full_curriculum = len(stage_plan) == len(default_stage_plan) and all(
        current.name == default.name and current.max_steps == default.max_steps
        for current, default in zip(stage_plan, default_stage_plan)
    )
    has_stage2048 = any(stage.name == "stage2048" for stage in stage_plan)
    has_stage4096 = any(stage.name == "stage4096" for stage in stage_plan)
    set_seed(args.seed)
    device = get_device()
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(device)

    output_root = Path(args.output_root)
    run_root = output_root / "runs" / slug
    benchmark_dir = output_root / "benchmarks" / slug
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    vocab_size = int(max(getattr(tokenizer, "vocab_size", 0), 50304))
    model_config = build_model_config(
        vocab_size,
        n_layer=args.n_layer,
        n_embd=args.n_embd,
        head_size=args.head_size,
    )
    build_model_from_config = build_model_from_config_factory(args)
    total_params = count_parameters(build_model_from_config(model_config, torch.device("cpu")))
    print(f"{label} parameter count: {total_params}", flush=True)
    if args.param_count_only:
        return

    binidx_manifest = prepare_rwkv_binidx(Path(args.data_dir), Path(args.binidx_dir))
    write_json(output_root / "rwkv_binidx_manifest.json", binidx_manifest)

    runtime_manifest = {
        "project_root": str(REPO_ROOT.resolve()),
        "output_root": str(output_root.resolve()),
        "data_dir": str(Path(args.data_dir).resolve()),
        "binidx_dir": str(Path(args.binidx_dir).resolve()),
        "tokenizer_name": args.tokenizer_name,
        "dtype": args.dtype,
        "device": str(device),
        "stages": [asdict(stage) for stage in stage_plan],
        "rwkv7_config": model_config,
        "official_repo_root": str(RWKV_ROOT.resolve()),
    }
    write_json(output_root / "runtime_manifest.json", runtime_manifest)
    write_json(
        output_root / "official_provenance.json",
        collect_official_provenance(
            repo_root=RWKV_ROOT.parent.parent,
            paper_url=PAPER_URL,
            train_entrypoint="scripts/local/run_c4_external_rwkv7_matched_budget_5090.py",
            patch_summary=[
                "wrapped the official RWKV-v7 train_temp model in the local matched-budget training and evaluation loop",
                "converted the existing GPT-2 memmaps to official single-document binidx datasets without re-tokenization",
                "preserved the official optimizer grouping: only large matrix weights use weight decay and att.w0 keeps 2x lr scaling",
            ],
            extra={
                "architecture": ARCHITECTURE,
                "label": label,
                "slug": slug,
                "model_config": model_config,
            },
        ),
    )

    train_prefix = Path(binidx_manifest["train"]["prefix"])
    previous_best_checkpoint: Path | None = None
    stage_summaries: list[dict[str, object]] = []
    for stage in stage_plan:
        stage_summary = train_stage_logits(
            stage=stage,
            stage_dir=run_root / stage.name,
            init_checkpoint=previous_best_checkpoint,
            args=args,
            device=device,
            model_config=model_config,
            build_model_from_config=build_model_from_config,
            create_optimizer=create_optimizer,
            load_optimizer_state=False,
            data_module_factory=lambda current_stage, prefix=train_prefix: RWKVBinidxDataModule(prefix, current_stage.block_size),
            compute_loss=compute_rwkv_loss,
            autocast_enabled=False,
        )
        stage_summaries.append(stage_summary)
        previous_best_checkpoint = Path(str(stage_summary["best_checkpoint"]))

    if has_stage2048 and (args.force_eval or not (benchmark_dir / "ppl_sweep_formal_2048.json").exists()):
        benchmark_checkpoint_logits(
            checkpoint_path=run_root / "stage2048" / "best.pt",
            benchmark_config_path=REPO_ROOT / "configs/benchmarks/long_context_formal.yaml",
            compute_config_path=REPO_ROOT / "configs/benchmarks/local_5090_formal.yaml",
            output_dir=benchmark_dir,
            eval_tag="formal_2048",
            data_dir=args.data_dir,
            tokenizer_name=args.tokenizer_name,
            device=device,
            dtype_name=args.dtype,
            build_model_from_config=build_model_from_config,
            evaluate_synthetic_batch=evaluate_synthetic_batch_rwkv,
            estimate_val_loss=estimate_val_loss_logits,
            autocast_enabled=False,
            run_synthetic=args.run_synthetic,
        )
    if has_stage4096 and (args.force_eval or not (benchmark_dir / "ppl_sweep_formal_4096.json").exists()):
        benchmark_checkpoint_logits(
            checkpoint_path=run_root / "stage4096" / "best.pt",
            benchmark_config_path=REPO_ROOT / "configs/benchmarks/long_context_formal_4096_full.yaml",
            compute_config_path=REPO_ROOT / "configs/benchmarks/local_5090_formal_4096_full.yaml",
            output_dir=benchmark_dir,
            eval_tag="formal_4096",
            data_dir=args.data_dir,
            tokenizer_name=args.tokenizer_name,
            device=device,
            dtype_name=args.dtype,
            build_model_from_config=build_model_from_config,
            evaluate_synthetic_batch=evaluate_synthetic_batch_rwkv,
            estimate_val_loss=estimate_val_loss_logits,
            autocast_enabled=False,
            run_synthetic=args.run_synthetic,
        )

    if has_stage2048:
        write_analysis_generic(
            output_root=output_root,
            benchmark_dir=benchmark_dir,
            stage_summaries=stage_summaries,
            slug=slug,
            model_id=model_id,
            label=label,
            architecture=ARCHITECTURE,
            official_codebase=OFFICIAL_CODEBASE,
            same_dataset=args.dataset_label,
        )


if __name__ == "__main__":
    main()
