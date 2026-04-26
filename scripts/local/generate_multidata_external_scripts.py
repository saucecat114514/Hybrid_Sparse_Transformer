"""
generate_multidata_external_scripts.py
=======================================
Generates TinyStories and WikiText-103 versions of all 9 external baseline training scripts
by adapting the existing C4 versions.

Key changes per generated script:
  1. STAGES: remove stage4096; use internal-matching step counts (stage256=400, stage1024=700, stage2048=900)
  2. Default --output-root: architecture-specific directory for new dataset
  3. Default --data-dir: TinyStories or WikiText-103 data path
  4. For RWKV-7: updated --binidx-dir default
  5. main(): stop after stage2048; remove stage4096 benchmark blocks

Run from repo root:
  python scripts/local/generate_multidata_external_scripts.py

Generated scripts will be written to the same directory as the C4 scripts.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parents[1]

TODAY = "20260415"

# Maps architecture -> (c4_script_stem, arch_slug, model_slug_in_run_dir)
ARCHITECTURES = [
    ("mamba",           "run_c4_external_mamba_matched_budget_5090",           "mamba_576x12"),
    ("retnet",          "run_c4_external_retnet_matched_budget_5090",           "retnet_512x8"),
    ("transformer_ls",  "run_c4_external_transformer_ls_matched_budget_5090",   "transformer_ls_512x8"),
    ("mega",            "run_c4_external_mega_matched_budget_5090",             "mega_512x9"),
    ("transformer_xl",  "run_c4_external_transformer_xl_matched_budget_5090",   "transformer_xl_528x8"),
    ("hyena",           "run_c4_external_hyena_matched_budget_5090",            "hyena_536x8"),
    ("xlstm",           "run_c4_external_xlstm_matched_budget_5090",            "xlstm_640x9"),
    ("rwkv7",           "run_c4_external_rwkv7_matched_budget_5090",            "rwkv7_384x9"),
    ("longconv",        "run_c4_external_longconv_matched_budget_5090",         "longconv_456x8"),
]

DATASETS = {
    "tinystories": {
        "data_dir":    "E:/Network_Sparsity/data/tinystories",
        "binidx_dir":  "E:/Network_Sparsity/data/tinystories_rwkv_binidx",
        "out_prefix":  "external_retrain_{arch}_tinystories_{date}",
        "script_prefix": "run_tinystories_external_{arch}_5090",
        "dataset_name": None,   # memmap; no HF dataset name needed
        "description": "TinyStories",
    },
    "wikitext103": {
        "data_dir":    "E:/Network_Sparsity/data/wikitext103_raw",
        "binidx_dir":  "E:/Network_Sparsity/data/wikitext103_rwkv_binidx",
        "out_prefix":  "external_retrain_{arch}_wikitext103_{date}",
        "script_prefix": "run_wikitext103_external_{arch}_5090",
        "dataset_name": "Salesforce/wikitext",  # for HF-based loaders
        "description": "WikiText-103",
    },
}

# Replacement STAGES block (3 stages only, internal-matching steps)
NEW_STAGES_BLOCK = """STAGES = [
    StageSpec("stage256",  256,  400, 100, 100, 50, 400, 16, 1),
    StageSpec("stage1024", 1024, 700,  30,  50, 25, 700,  8, 2),
    StageSpec("stage2048", 2048, 900,  20,  50, 25, 900,  4, 2),
]
"""


def replace_stages_block(src: str) -> str:
    """Replace the STAGES = [...] block (4 stages) with the 3-stage version."""
    pattern = re.compile(
        r"STAGES\s*=\s*\[\s*"
        r"StageSpec\([^)]+\),\s*"
        r"StageSpec\([^)]+\),\s*"
        r"StageSpec\([^)]+\),\s*"
        r"StageSpec\([^)]+\),\s*"  # stage4096
        r"\]",
        re.DOTALL,
    )
    result, n = pattern.subn(NEW_STAGES_BLOCK.strip(), src)
    if n == 0:
        print("  [warn] STAGES replacement not found — check pattern")
    return result


def replace_output_root_default(src: str, arch: str, dataset_key: str) -> str:
    """Replace the default --output-root value."""
    ds = DATASETS[dataset_key]
    new_root = "E:/Network_Sparsity/" + ds["out_prefix"].format(arch=arch, date=TODAY)
    # Match: default="E:/Network_Sparsity/external_retrain_<anything>"
    pattern = re.compile(r'(--output-root["\s,]+default=")[^"]*(")')
    result, n = pattern.subn(rf'\g<1>{new_root}\g<2>', src)
    if n == 0:
        print("  [warn] --output-root default replacement not found")
    return result


def replace_data_dir_default(src: str, dataset_key: str) -> str:
    """Replace the default --data-dir value."""
    ds = DATASETS[dataset_key]
    new_dir = ds["data_dir"]
    # Match: default="E:/Network_Sparsity/data/c4_en_100m" (or other existing value)
    pattern = re.compile(r'(--data-dir["\s,]+default=")[^"]*(")')
    result, n = pattern.subn(rf'\g<1>{new_dir}\g<2>', src)
    if n == 0:
        print("  [warn] --data-dir default replacement not found")
    return result


def replace_binidx_dir_default(src: str, dataset_key: str) -> str:
    """Replace --binidx-dir default (RWKV-7 only)."""
    if "--binidx-dir" not in src:
        return src
    ds = DATASETS[dataset_key]
    new_dir = ds["binidx_dir"]
    pattern = re.compile(r'(--binidx-dir["\s,]+default=")[^"]*(")')
    result, n = pattern.subn(rf'\g<1>{new_dir}\g<2>', src)
    if n == 0:
        print("  [warn] --binidx-dir default replacement not found")
    return result


def replace_rwkv_binidx_prefix(src: str, dataset_key: str) -> str:
    """For RWKV-7: update the hardcoded 'train_gpt2_c4' / 'val_gpt2_c4' prefixes."""
    if "train_gpt2_c4" not in src:
        return src
    prefix = "train_gpt2_ts" if dataset_key == "tinystories" else "train_gpt2_wt103"
    val_prefix = "val_gpt2_ts" if dataset_key == "tinystories" else "val_gpt2_wt103"
    src = src.replace('"train_gpt2_c4"', f'"{prefix}"')
    src = src.replace('"val_gpt2_c4"', f'"{val_prefix}"')
    return src


def remove_stage4096_main_block(src: str) -> str:
    """
    Remove the stage4096 benchmark evaluation block from main().
    Targets the pattern: if args.force_eval or not (benchmark_dir / "ppl_sweep_formal_4096.json")...
    and the corresponding synthetic_formal_4096 block.
    """
    # Remove the 4096-specific if-blocks (ppl and synthetic)
    # Pattern: starts with `    if args.force_eval or not (benchmark_dir / "...4096` up to next top-level if
    pattern_4096 = re.compile(
        r'[ \t]+if\s+(?:args\.force_eval\s+or\s+not\s*)?\(benchmark_dir\s*/\s*"(?:ppl_sweep_formal|synthetic_formal)_4096[^"]*"\)\.exists\(\)[^\n]*\n'
        r'(?:[ \t]+.*\n)*?'
        r'(?=[ \t]+(?:if|write_analysis|\w+_best_model\s*=|stage2048_best_model|stage4096_best_model|$))',
        re.MULTILINE,
    )
    result = pattern_4096.sub("", src)

    # Also remove stage4096_best_model assignment
    result = re.sub(r'[ \t]+stage4096_best_model\s*=.*\n', "", result)

    # Remove references to stage4096 in write_analysis calls
    result = re.sub(r'[ \t]*ppl_4096\s*=.*\n', "", result)
    result = re.sub(r'[ \t]*synth_4096\s*=.*\n', "", result)
    result = re.sub(r'[ \t]*"val_loss_4096"[^\n]*\n', "", result)
    result = re.sub(r'[ \t]*"val_ppl_4096"[^\n]*\n', "", result)
    result = re.sub(r'[ \t]*"passkey_4096"[^\n]*\n', "", result)
    result = re.sub(r'[ \t]*"multi_needle_4096"[^\n]*\n', "", result)
    result = re.sub(r',\s*"val_loss_4096"[^}]*', "", result)
    result = re.sub(r',\s*"passkey_4096"[^}]*', "", result)
    result = re.sub(r',\s*"multi_needle_4096"[^,}]*', "", result)

    # Remove 4096 lines in write_analysis findings
    result = re.sub(r"[ \t]*f\"- `.*4096.*`.*\n", "", result)

    return result


def remove_same_curriculum_4096_from_fairness(src: str) -> str:
    """Remove stage4096 from same_cumulative_max_steps and same_curriculum lists."""
    # e.g. "same_curriculum": [256, 1024, 2048, 4096],
    src = re.sub(r'(\[256,\s*1024,\s*2048),\s*4096(\])', r'\1\2', src)
    # e.g. "same_cumulative_max_steps": [1200, 1800, 2200, 2500],
    src = re.sub(r'(\[1200,\s*1800,\s*2200),\s*2500(\])', r'\1\2', src)
    # matched_tokens_per_step: remove 4096 entry
    src = re.sub(r',\s*"4096":\s*\d+', "", src)
    return src


def add_dataset_docstring(src: str, arch: str, dataset_key: str) -> str:
    """Update the module-level description string."""
    ds = DATASETS[dataset_key]
    old_desc = rf'Train a matched-budget external.*?baseline on C4'
    new_desc = f"Train a matched-budget external {arch} baseline on {ds['description']}"
    src = re.sub(old_desc, new_desc, src, flags=re.IGNORECASE)
    return src


def process_script(src: str, arch: str, dataset_key: str) -> str:
    """Apply all transformations to turn a C4 script into a dataset-specific script."""
    src = replace_stages_block(src)
    src = replace_output_root_default(src, arch, dataset_key)
    src = replace_data_dir_default(src, dataset_key)
    src = replace_binidx_dir_default(src, dataset_key)
    src = replace_rwkv_binidx_prefix(src, dataset_key)
    src = remove_stage4096_main_block(src)
    src = remove_same_curriculum_4096_from_fairness(src)
    src = add_dataset_docstring(src, arch, dataset_key)
    # Add a header comment to mark it as generated
    header = (
        f'# Auto-generated from run_c4_external_{arch}_matched_budget_5090.py\n'
        f'# Dataset: {DATASETS[dataset_key]["description"]}\n'
        f'# Generator: scripts/local/generate_multidata_external_scripts.py\n\n'
    )
    return header + src


def main() -> None:
    generated: list[Path] = []
    errors: list[str] = []

    for arch, c4_stem, model_slug in ARCHITECTURES:
        c4_path = SCRIPTS_DIR / f"{c4_stem}.py"
        if not c4_path.exists():
            print(f"[ERROR] C4 script not found: {c4_path}")
            errors.append(str(c4_path))
            continue

        src = c4_path.read_text(encoding="utf-8")

        for dataset_key, ds in DATASETS.items():
            out_name = ds["script_prefix"].format(arch=arch) + ".py"
            out_path = SCRIPTS_DIR / out_name

            print(f"Generating {out_name} ...")
            transformed = process_script(src, arch, dataset_key)
            out_path.write_text(transformed, encoding="utf-8")
            generated.append(out_path)
            print(f"  -> {out_path}")

    print(f"\n{'='*60}")
    print(f"Generated {len(generated)} scripts.")
    if errors:
        print(f"ERRORS ({len(errors)}):")
        for e in errors:
            print(f"  {e}")
    print("\nNext steps:")
    print("  1. Review generated scripts (especially STAGES and main() blocks).")
    print("  2. Run RWKV-7 binidx conversion before training RWKV-7 baselines.")
    print("  3. Run each script with: conda run -n pytorch-cu128 python <script>.py")


if __name__ == "__main__":
    main()
