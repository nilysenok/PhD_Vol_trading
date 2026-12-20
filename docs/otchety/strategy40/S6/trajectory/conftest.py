"""Resolve the existing in-memory implementations without traversing run directories."""
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),*(str(here.parent/name) for name in ("morning","conflict","rotation","bounce","."))]
