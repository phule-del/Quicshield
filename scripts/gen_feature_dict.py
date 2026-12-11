"""
Auto-generate docs/feature_dictionary.md from the feature registry.
Run: python scripts/gen_feature_dict.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from features.feature_registry import generate_feature_dictionary_md

out_path = Path(__file__).parent.parent / "docs" / "feature_dictionary.md"
out_path.parent.mkdir(parents=True, exist_ok=True)
md = generate_feature_dictionary_md()
out_path.write_text(md, encoding="utf-8")
print(f"Feature dictionary written to: {out_path}")
print(f"Total features: {md.count('| `')}")
