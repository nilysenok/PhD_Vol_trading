"""S-T-DATA, общее для тестов: подключение мутантов (env T_DATA_MUT_DIR — каталог копий модулей), синтетика, независимый оракул (QR, не lstsq)."""
import importlib.util
import os
import sys
from functools import lru_cache

import numpy as np

import models_v2.s18  # noqa: F401  (пакет до подмены модулей)


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location("models_v2.s18." + name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["models_v2.s18." + name] = mod
    spec.loader.exec_module(mod)
    setattr(sys.modules["models_v2.s18"], name, mod)


_MUT = os.environ.get("T_DATA_MUT_DIR")
if _MUT:                                         # мутант: копии из каталога scratchpad подменяют модули процесса
    for _n in ("t_data", "t_data_chk"):
        if os.path.exists(os.path.join(_MUT, _n + ".py")):
            _load(_n, os.path.join(_MUT, _n + ".py"))

from models_v2.s18 import t_data as T  # noqa: E402
from models_v2.s18 import t_data_chk as CHK  # noqa: E402

NB = 20


@lru_cache(maxsize=1)
def synth_inputs():
    import test_s18_c_synth as S
    return S.make(seed=3, nd=360)


@lru_cache(maxsize=1)
def synth_labels():
    return T.build_labels(synth_inputs())


def proj_norm2(y: np.ndarray, X: np.ndarray) -> float:
    """‖P y‖² через QR (независимо от lstsq автора); X без нулевых столбцов, полного ранга."""
    q, _ = np.linalg.qr(X)
    c = q.T @ y
    return float(c @ c)


def oracle(r: np.ndarray, f: np.ndarray, g: np.ndarray) -> dict:
    """c, ell, pprime, u, nlag0 по разд. 2.1–2.2: лаги g_{k−1}, g_{k−2} по номеру бара, NaN/k<j → 0."""
    cov = np.isfinite(f)
    n = len(r)
    G = np.zeros((n, 2))
    nl = 0
    for j in (1, 2):
        for k in np.flatnonzero(cov):
            if k - j >= 0 and np.isfinite(g[k - j]):
                G[k, j - 1] = g[k - j]
            else:
                nl += 1
    rc, fc = r[cov], f[cov]
    c = proj_norm2(rc, fc[:, None])
    p1 = proj_norm2(rc, np.column_stack([fc, G[cov]]))
    return dict(c=c, ell=p1 - c, pprime=float(rc @ rc) - p1, u=float(np.square(r[~cov]).sum()), nlag0=nl)
