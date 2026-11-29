"""Р5-VER7: разведка структуры pkl C7 ANC h5 (только чтение). Запуск: python3 -W ignore z0_pkl.py"""
import pickle
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[4]
T = R / "data/regen/gl3v/T4"


def show(o, pre="", dep=0):
    if dep > 3:
        return
    if isinstance(o, dict):
        for k, v in o.items():
            t = type(v).__name__
            ex = ""
            if hasattr(v, "shape"):
                ex = f" shape={v.shape}"
            elif isinstance(v, (list, tuple, dict)):
                ex = f" len={len(v)}"
            elif isinstance(v, (int, float, str)):
                ex = f" = {str(v)[:100]}"
            print(f"{pre}{k!r}: {t}{ex}")
            show(v, pre + "   ", dep + 1)
    elif isinstance(o, (list, tuple)) and o and dep < 3:
        print(f"{pre}[0]: {type(o[0]).__name__} {str(o[0])[:160]}")
        show(o[0], pre + "   ", dep + 1)


for n in sys.argv[1:]:
    u = pickle.load(open(T / n, "rb"))
    print("=====", n, type(u).__name__)
    show(u)
