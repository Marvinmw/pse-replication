"""Run the four evidence checks added for the revised paper (offline, no model inference)."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKS = [("injected controls (90)", "injected_controls/check_controls.py"),
          ("temperature scaling (8 models)", "temperature/recompute_temperature.py"),
          ("Codestral-22B exclusion", "codestral/check_codestral.py"),
          ("double annotation (900 variants)", "double_annotation/check_double_annotation.py")]

for name, rel in CHECKS:
    spec = importlib.util.spec_from_file_location(rel, HERE / rel)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    print(f"== {name}")
    mod.main()
print("All evidence checks passed.")
