"""Rebuild every report in order: SQL audit -> model -> controls -> risk register."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

for step in ["data_audit", "model", "model_controls", "risk_register"]:
    print(f"\n===== {step} =====")
    runpy.run_path(str(Path(__file__).parent / "src" / f"{step}.py"), run_name="__main__")
