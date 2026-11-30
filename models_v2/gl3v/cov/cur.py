"""Одна клетка «модель × горизонт» — одно число (Р7-SVOD10): текущая = рекомендованная версия, лучшая = точная, обе — из манифеста FIX действующего выпуска.

Единственное определение для SVOD, главной таблицы (COVERAGE), таблиц главы 3 и слайдов. Число клетки — `m17_full_cal` версии (М17 full, ключи FIX, 4 знака);
М17 на общих ключах семи рядов, D1 и печатное число диссертации — другие величины и всегда подписаны отдельно. Номер выпуска — `release` манифеста.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import src

MODELS3 = ("HAR-J", "XGBoost", "LightGBM")
ACCEPTED = ("exact", "simple", "extra:прежняя", "extra:промежуточная")  # роли версий, принятых процедурой (R1 или (42)); справочные, контроли и «не принята» — нет


def kl_ru(kl: str) -> str:
    return kl.replace("KL", "КЛ")


@dataclass(frozen=True)
class Ver:
    sid: str
    kl: str
    m17: float  # m17_full_cal манифеста
    dev: float | None
    role: str

    @property
    def label(self) -> str:
        """Подпись версии: id и калибровка («T3S4.h5.S1, КЛ1»)."""
        return f"{self.sid}, {kl_ru(self.kl)}"

    @property
    def key(self) -> tuple:
        return (self.sid, self.kl)


@dataclass(frozen=True)
class One:
    model: str
    h: int
    release: int
    cur: Ver  # рекомендованная — «текущая» клетка
    best: Ver  # точная — «лучшая»
    strongest: Ver  # наименьшая М17 dev среди версий, принятых процедурой ((126): точная должна быть ею)

    @property
    def best_is_strongest(self) -> bool:
        return self.best.key == self.strongest.key


def ver(v: dict) -> Ver:
    return Ver(v["series_id"], v["kl"], float(v["m17_full_cal"]), (v.get("numbers") or {}).get("m17_dev"), v["role"])


def own(vers: list, model: str) -> list:
    """Версии самой модели: без HAR-C (другая модель манифеста) и без контролей HAR-RV (101)."""
    return [v for v in vers if v["model"] == model and v.get("series_id") != src.HARC_ID and not src.is_control(v)]


def pick(vers: list, model: str, h: int, release: int) -> One:
    mine = own(vers, model)
    where = f"{model} h={h}"
    rec = [v for v in mine if v.get("recommended")]
    exact = [v for v in mine if v["role"] == "exact"]
    if len(rec) != 1 or len(exact) != 1:
        raise SystemExit(f"ОТКАЗ: {where}: в манифесте рекомендованных {len(rec)}, точных {len(exact)}; нужно по одной")
    acc = [ver(v) for v in mine if v["role"].startswith(ACCEPTED) and (v.get("numbers") or {}).get("m17_dev") is not None]
    ex = ver(exact[0])
    strong = min(acc, key=lambda x: (x.dev, x.key != ex.key)) if acc else ex
    return One(model, h, release, ver(rec[0]), ex, strong)


def read(root=src.ROOT) -> dict:
    """(модель, h) -> One по манифестам FIX_h1/5/22.json: рекомендованная = текущая, точная = лучшая."""
    rel = src.release(root)
    return {(m, h): pick(vs, m, h, rel) for h, vs in src.manifests(root).items() for m in MODELS3}


PRINT_ROW = {"HAR-J": "HAR-J", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "Гибрид": "Гибридная"}  # строка таблицы 3.7 диссертации в TAB_CELLS.csv (full D1)


def printed(root=src.ROOT) -> dict:
    """(модель, h) -> печатное число диссертации (табл. 3.7, full D1; текст ячейки как в `TAB_CELLS.csv`). Это не М17: отдельный столбец «печать», с числом клетки не сравнивается."""
    rows = {(r["строка"], r["столбец"]): r["диссертация_печать"] for r in src.rows(root, f"{src.OT}/TAB/TAB_CELLS.csv") if r["таблица"] == "3.7"}
    out = {}
    for m, row in PRINT_ROW.items():
        for h in src.HS:
            if (row, f"H={h}") not in rows:
                raise SystemExit(f"ОТКАЗ: TAB_CELLS.csv: нет печатного числа табл. 3.7, строка {row}, H={h}")
            out[(m, h)] = rows[(row, f"H={h}")]
    return out


def reached(m17: float, goal: float | None) -> bool | None:
    """«Цель достигнута» = М17 full рекомендованной версии ≤ цели; цели нет — None."""
    return None if goal is None else m17 <= goal


def strongest_note(o: One) -> str:
    if o.best_is_strongest:
        return ""
    return (f"точная {o.best.label} не сильнейшая по М17 dev: сильнейшая {o.strongest.label} ({src.f4(o.strongest.dev)} против {src.f4(o.best.dev)}); "
            "роль «точная» строго по (126) — с выпуска R10")


def against(dm: list, o: One) -> str:
    """Подпись значимости гибрида против модели клетки: против какой версии посчитана (база строки FINAL_ZH1.csv) и совпадает ли она с точной / сильнейшей."""
    sel = [r for r in dm if int(r["h"]) == o.h and r["base"].startswith(o.model + ":")]
    if len(sel) != 1:
        raise SystemExit(f"ОТКАЗ: {o.model} h={o.h}: строк основной статистики {len(sel)}, нужна одна")
    b = (sel[0]["base_id"], sel[0]["base_kl"])
    lab = f"{b[0]}, {kl_ru(b[1])}"
    if b == o.best.key and o.best_is_strongest:
        return f" [база {lab} — точная и сильнейшая]"
    if b == o.best.key:
        return f" [база {lab} — точная, но не сильнейшая ({o.strongest.label}): против сильнейшей значимость не посчитана]"
    return f" [база {lab} — не точная ({o.best.label}): значимость против точной не посчитана]"
