"""
backend/scripts/try_scoring.py: score a two-visit example with the REAL artifacts in ml/models.
Run from the repo root (venv311):   python backend/scripts/try_scoring.py
The numbers are the volumes FastSurfer produced for OAS2_0001_MR1 (visit 1); visit 2 is invented (hippocampus -4%,
ventricles +3%, MMSE -1 a year later) to show the progression block. Education years is a placeholder.
"""
import json
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("ML_SRC_PATH", str(ROOT / "ml" / "src"))
from app.services.scoring import ScoringService, VisitInput  # noqa: E402

svc = ScoringService.from_dir(ROOT / "ml" / "models", icv_proxy_path=str(ROOT / "ml" / "icv_proxy_v1.json"))
v1 = VisitInput(hippocampus_mm3=7984, ventricles_mm3=78610, entorhinal_mm3=2892, mask_vol_mm3=1797828, mmse=27, age=87,
                sex="Male", education_years=12, visit_date=date(2024, 3, 1), volume_source="fastsurfer")
v2 = VisitInput(hippocampus_mm3=7984 * 0.96, ventricles_mm3=78610 * 1.03, entorhinal_mm3=2892 * 0.98, mask_vol_mm3=1797828, mmse=26,
                age=88, sex="Male", education_years=12, visit_date=date(2025, 3, 1), volume_source="fastsurfer")
for title, args in (("VISIT 1", dict(visit=v1)), ("VISIT 2", dict(visit=v2, baseline=v1))):
    out = svc.analyze(**args)
    out.pop("features")
    print(f"\n===== {title} =====")
    print(json.dumps(out, indent=2, default=str))
