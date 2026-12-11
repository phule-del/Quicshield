"""
scripts/finalize_model.py

After running `quicshield run-ablation`, this script copies the best
variant model (D = full pipeline) to the path that `quicshield score`
expects: data/processed/models/tier1_xgboost.json

Run after ablation:
    python scripts/finalize_model.py
"""
import shutil
from pathlib import Path

models_dir = Path("data/processed/models")

src_json = models_dir / "tier1_variant_D.json"
src_pkl  = models_dir / "tier1_variant_D_calibrated.pkl"
src_meta = models_dir / "tier1_variant_D.meta.json"

dst_json = models_dir / "tier1_xgboost.json"
dst_pkl  = models_dir / "tier1_xgboost_calibrated.pkl"
dst_meta = models_dir / "tier1_xgboost.meta.json"

if not src_json.exists():
    print(f"ERROR: {src_json} not found. Run `quicshield run-ablation` first.")
    raise SystemExit(1)

for src, dst in [(src_json, dst_json), (src_pkl, dst_pkl), (src_meta, dst_meta)]:
    if src.exists():
        shutil.copy2(src, dst)
        print(f"Copied: {src.name} -> {dst.name}")

print("\nDone. You can now run:")
print("  quicshield score --features data/processed/features.parquet")
