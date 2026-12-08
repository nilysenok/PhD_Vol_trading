"""Пути рядов трёх закрытых компонент (только чтение соседних копий) и ожидаемые sha256 из их записок (Z01)."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
UP = REPO.parent
HARJ_ROOT = UP / "PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2"
LGBM_ROOT = UP / "PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady"
LGBM_DOCS = UP / "PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/nh/ryady"
XGB_ROOT = UP / "PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/ryady_x026"
XGB_DOCS = UP / "PhD_Vol_trading_gl3v_xgb/docs/plany/xgb/tik/itog_x026"
ZAPISKI = {
    "harj": HARJ_ROOT / "ZAPISKA_CHATAM.md",
    "lgbm": LGBM_DOCS / "SHA256SUMS.txt",  # суммы, на которые ссылается ZAPISKA_GIBRIDU.md
    "xgb": XGB_DOCS / "RYADY.md",
}
HARJ_K = "HARJ_K14.L6250.J5-6-8-10-12.W62.U125"
PERIODY = ("full", "T2019", "Y2026")
HORIZONTY = (1, 5, 22)
_SHA = re.compile(r"([A-Za-z0-9_./+\-]+\.parquet)\s*(?:—|\s)\s*([0-9a-f]{64})|([0-9a-f]{64})\s+([A-Za-z0-9_./+\-]+\.parquet)")


def harj(period: str, h: int, poteri: bool = False) -> Path:
    """Файл ряда (или дневных потерь) HAR-J K14; потерь для Y2026 у HAR-J нет."""
    if period == "Y2026":
        if poteri:
            raise FileNotFoundError("у HAR-J нет файла потерь Y2026: потери считаются из f и rv")
        return HARJ_ROOT / f"ryady_2026/{HARJ_K}_Y2026_h{h}.parquet"
    if poteri:
        name = f"{HARJ_K}_POTERI_{period}_h{h}"
    else:
        name = f"{HARJ_K}_h{h}" if period == "full" else f"{HARJ_K}_{period}_h{h}"
    return HARJ_ROOT / f"ryady/{name}.parquet"


def lgbm_key(period: str, h: int, bez_signala: bool = False) -> str:
    """Ключ базовой версии LightGBM (h22 — с сигналом `k1`); `bez_signala` — строка сравнения h22."""
    if h == 22:
        return f"{period}_h22" if bez_signala else f"{period}_h22k1"
    return f"{period}_h{h}"


def lgbm(kind: str, key: str) -> Path:
    """kind: 'ryad' | 'poteri' | 'zerna'; key — как в записке (`full_h5`, `T2019_h1P`, `Y2026_h22k1`…)."""
    pre = {"ryad": "", "poteri": "POTERI_", "zerna": "ZERNA_"}[kind]
    head, _, tail = key.partition("_")
    sub = "ryady_2026/" if head == "Y2026" else ""
    return LGBM_ROOT / f"{sub}LGBM_NH_{pre}{head}_{tail}.parquet"


def xgb(period: str, h: int, poteri: bool = False) -> Path:
    if period == "Y2026":
        raise FileNotFoundError("у XGBoost нет рядов Y2026 (строки 2026 года только в period2/cells)")
    mid = "POTERI_" if poteri else ""
    tag = "" if period == "full" and not poteri else f"{period}_"
    return XGB_ROOT / f"XGB_X026_{mid}{tag}h{h}.parquet"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ozhidaemye(comp: str) -> dict:
    """Имя файла parquet → sha256 из записки компоненты."""
    out = {}
    for line in ZAPISKI[comp].read_text(encoding="utf-8").splitlines():
        m = _SHA.search(line)
        if m:
            name, s = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
            out[Path(name).name] = s
    return out
