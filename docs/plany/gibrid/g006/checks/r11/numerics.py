"""Reuse own previously audited rational interval arithmetic, without any data reader."""
import importlib.util
from pathlib import Path
_spec=importlib.util.spec_from_file_location('r11_independent_integer_intervals',Path(__file__).resolve().parents[1]/'r10b/intervals.py')
_module=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_module)
qlike_bounds=_module.qlike_bounds
