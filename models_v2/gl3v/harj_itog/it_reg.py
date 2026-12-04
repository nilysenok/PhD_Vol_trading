"""HARJ-ITOG: регистрация пар отдельного прогона 2019 (id `<клетка>.T2019`, h) ДО счёта и запись результата (QLIKE валидации 2018 той же оценкой) — только через `common/reestr.py`.
Шесть пар: выбранная спецификация и формула 2.6 × три горизонта. Тесты подменяют `S.REGISTRY` временным файлом."""
from __future__ import annotations

from models_v2.gl3v.common import reestr

from . import it_spec as S

SPECS = (S.SELECTED, S.FORMULA26)


def registry():
    return S.REGISTRY or reestr.REESTR


def is_registered(st, h: int) -> bool:
    return any(r["kind"] == "reg" and r["id"] == S.T2019_ID[st.id] and r.get("h") == str(h) for r in reestr.read(registry()))


def register_all() -> list:
    """Регистрация шести пар; если хоть одна уже есть — отказ без записи. Требует записи гипотезы до счёта."""
    if not (S.DOCS / "TEST2019_DO_SCHETA.md").exists():
        raise SystemExit("гипотеза TEST2019_DO_SCHETA.md не записана до счёта")
    done = [(S.T2019_ID[s.id], h) for s in SPECS for h in S.HORIZONS if is_registered(s, h)]
    if done:
        raise SystemExit(f"уже зарегистрированы: {done}")
    code = S.code_sha()
    for s in SPECS:
        for h in S.HORIZONS:
            reestr.register(S.T2019_ID[s.id], S.TEAM, S.CYCLE, "dev", code, S.params_sha(s, h), f"HARJ ITOG тест 2019 отдельным прогоном ({s.id}); код {code[:16]}", path=registry(), h=h)
    return [f"{S.T2019_ID[s.id]}.h{h}" for s in SPECS for h in S.HORIZONS]


def need_registered() -> None:
    miss = [f"{S.T2019_ID[s.id]}.h{h}" for s in SPECS for h in S.HORIZONS if not is_registered(s, h)]
    if miss:
        raise SystemExit(f"не зарегистрированы до счёта: {miss}")
    reg = [r for r in reestr.read(registry()) if r["kind"] == "reg" and r["id"] in S.T2019_ID.values()]
    if any(r["code_sha"] != S.code_sha() for r in reg):
        raise SystemExit("sha счётного кода изменился после регистрации — расчёт остановлен")


def record(st, h: int, m17_val2018: float) -> None:
    reestr.record(S.T2019_ID[st.id], m17_val2018, registry(), h=h)
