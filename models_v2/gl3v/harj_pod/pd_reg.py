"""HARJ-POD: регистрация пар (id, h) и (id.T2019, h) ДО счёта и запись результатов — только через `common/reestr.py`. Отбор строк реестра — ТОЛЬКО по множеству пар карточки (`S.pairs`), не по префиксу id.
Пары клеток с готовыми рядами (`istochnik`) уже зарегистрированы кругом-источником; их тест 2019 регистрируется здесь, если пары ещё нет (например, у K5.k1-N-W6 она есть от пакета ITOG)."""
from __future__ import annotations

from datetime import datetime

from models_v2.gl3v.common import reestr

from . import pd_spec as S


def registry():
    return S.REGISTRY or reestr.REESTR


def rows() -> list:
    return reestr.read(registry())


def cycle(n: int) -> str:
    return f"POD{n}"


def has(kind: str, cid: str, h: int, rs=None) -> bool:
    return any(r["kind"] == kind and r["id"] == cid and r.get("h") == str(h) for r in (rs if rs is not None else rows()))


def mine(cells) -> list:
    """Строки реестра карточки: id и h входят в множество пар карточки (`S.pairs`); пары готовых рядов круга-источника — тоже."""
    keys = {(i, str(h)) for i, h in S.pairs(cells)} | {(c.id, str(h)) for c in cells for h in S.HORIZONS}
    return [r for r in rows() if (r["id"], r.get("h")) in keys]


def note(n: int, c: S.Cell) -> str:
    return f"HARJ POD K{n} клетка {c.id}; карточка {S.card_sha(n)[:16]}; код {S.code_sha()[:16]}; входы {S.inputs_sha()[:16]}"


def to_register(cells) -> list:
    """[(клетка, h, тест?)]: пары, которых в реестре ещё нет. Готовые ряды без пары в реестре — отказ (нечего просматривать вслепую)."""
    rs, out = rows(), []
    for c in cells:
        for h in S.HORIZONS:
            if c.istochnik and not has("reg", c.id, h, rs):
                S.die(f"{c.id} h{h}: готовый ряд {c.istochnik}, но пары нет в реестре")
            if not c.istochnik:
                out.append((c, h, False))
            out.append((c, h, True))
    return [(c, h, t) for c, h, t in out if not has("reg", c.t2019_id if t else c.id, h, rs)]


def register_all(n: int, cells) -> list:
    """Регистрация недостающих пар до счёта; если какая-то пара карточки уже зарегистрирована этим кругом — отказ без записи (частичной регистрации не бывает)."""
    S.read_cells(n)
    done = [r["id"] + f".h{r['h']}" for r in mine(cells) if r["kind"] == "reg" and r["cycle"] == cycle(n)]
    if done:
        S.die(f"уже зарегистрированы кругом {n}: {done}")
    todo = to_register(cells)
    for c, h, t in todo:
        reestr.register(c.t2019_id if t else c.id, S.TEAM, cycle(n), "dev", S.code_sha(), S.params_sha(c, h, t), note(n, c) + ("; тест 2019 отдельным прогоном" if t else ""), path=registry(), h=h)
    return [f"{c.t2019_id if t else c.id}.h{h}" for c, h, t in todo]


def need_registered(n: int, cells) -> None:
    """Расчёт запрещён, пока не зарегистрированы все пары карточки, и после правки счётного кода или карточки (строки этого круга)."""
    miss = [f"{i}.h{h}" for i, h in S.pairs(cells) if not has("reg", i, h)] + [f"{c.id}.h{h}" for c in cells if c.istochnik for h in S.HORIZONS if not has("reg", c.id, h)]
    if miss:
        S.die(f"не зарегистрированы до счёта: {miss}")
    reg = [r for r in mine(cells) if r["kind"] == "reg" and r["cycle"] == cycle(n)]
    if any(r["code_sha"] != S.code_sha() for r in reg):
        S.die("sha счётного кода изменился после регистрации — расчёт остановлен")
    if any(f"карточка {S.card_sha(n)[:16]}" not in r["note"] for r in reg):
        S.die("карточка изменена после регистрации — расчёт остановлен")


def record(cid: str, h: int, q: float) -> bool:
    """Результат пары (QLIKE dev у (id, h); QLIKE валидации 2018 у (id.T2019, h)); если результат уже есть (пара прежнего круга) — не пишет, возвращает False."""
    if has("res", cid, h):
        return False
    reestr.record(cid, q, registry(), h=h)
    return True


def counts(cells) -> dict:
    """Число строк реестра по множеству пар карточки (не по префиксу)."""
    m = mine(cells)
    return {"reg": sum(r["kind"] == "reg" for r in m), "res": sum(r["kind"] == "res" for r in m)}


def check(n: int, cells) -> list:
    """Только чтение: каждая пара карточки зарегистрирована ровно один раз; регистрации этого круга несут sha карточки; регистрация раньше любого ряда клетки."""
    bad, rs = [], rows()
    for i, h in S.pairs(cells):
        k = [r for r in rs if r["kind"] == "reg" and r["id"] == i and r.get("h") == str(h)]
        if len(k) != 1:
            bad.append(f"{i} h{h}: регистраций {len(k)}")
        elif k[0]["cycle"] == cycle(n) and f"карточка {S.card_sha(n)[:16]}" not in k[0]["note"]:
            bad.append(f"{i} h{h}: sha карточки не совпадает с регистрацией")
    for c in cells:
        for h in S.HORIZONS:
            ps = [] if c.istochnik else [S.series_path(c, h, w, n) for w in ("dev", "full")]
            ps = [p for p in ps + [S.test_path(c, h, n)] if p.exists()]
            reg = [r for r in rs if r["kind"] == "reg" and r["id"] in (c.id, c.t2019_id) and r["cycle"] == cycle(n) and r.get("h") == str(h)]
            if ps and reg and min(p.stat().st_mtime for p in ps) < min(datetime.fromisoformat(r["time"]).timestamp() for r in reg):
                bad.append(f"{c.id} h{h}: ряд записан раньше регистрации")
    return bad
