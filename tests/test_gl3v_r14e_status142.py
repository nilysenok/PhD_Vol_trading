"""(142), замечание 2 ревью (мутант г): статус цели HAR-J считается по рекомендованной версии и стоит в строке «HAR-J (простая)»; основная (точная) строка статуса не несёт.

Синтетика: на h1 точная проходит цель, рекомендованная нет; на h5 — наоборот. Боевые функции: `tab3.cell.rows`, `svod.cur.rows`, `cov.cells.build`.
Мутант «статус по точной» — подмена исходника боевой функции / `_yes` (monkeypatch, восстанавливается).
"""
import inspect
import textwrap

from models_v2.gl3v.cov import cells as CC, src as csrc
from models_v2.gl3v.svod import cur
from models_v2.gl3v.tab3 import cell, spec

COL = "достигнута (текущая ≤ цели)"
GOAL = {h: spec.TARGETS[("HAR-J", h)] for h in spec.HS}


def _v(model, sid, val, roles, rec):
    return {"model": model, "series_id": sid, "kl": "KL1", "role": roles[0], "roles": list(roles), "recommended": rec, "m17_full_cal": val}


def _snap(exact: dict, rec: dict):
    """exact/rec: h → число точной / рекомендованной HAR-J; равные числа на h22 — одна версия на обе роли."""
    fix = {}
    for h in spec.HS:
        vs = []
        if exact[h] == rec[h]:
            vs.append(_v("HAR-J", f"HJ{h}", exact[h], ("exact", "recommended"), True))
        else:
            vs += [_v("HAR-J", f"HJX{h}", exact[h], ("exact",), False), _v("HAR-J", f"HJR{h}", rec[h], ("recommended",), True)]
        vs += [_v(m, f"{m}{h}", 0.01, ("exact", "recommended"), True) for m in ("XGBoost", "LightGBM")]
        fix[str(h)] = {"release": 14, "versions": vs}
    snap = {"fix": fix}
    snap.update({f"hyb_h{h}": {"m17_full": 0.01, "id": f"HY{h}", "kl": "KL1"} for h in spec.HS})
    return snap


class _Inp:
    def o(self, *a):
        return "0,5"


# h1: точная проходит, рекомендованная нет; h5: точная не проходит, рекомендованная да; h22: одна версия, не проходит
EXACT = {1: GOAL[1] - 0.05, 5: GOAL[5] + 0.05, 22: GOAL[22] + 0.05}
REC = {1: GOAL[1] + 0.05, 5: GOAL[5] - 0.05, 22: GOAL[22] + 0.05}
WANT = {1: "нет", 5: "да"}


def _by(rows, name, h):
    got = [r for r in rows if r["модель"] == name and r["h"] == h]
    assert len(got) == 1
    return got[0]


def test_cell_status_is_by_recommended_in_simple_row():
    rows = cell.rows(_Inp(), _snap(EXACT, REC))
    for h, w in WANT.items():
        assert _by(rows, cell.HJ_SIMPLE, h)[COL] == w
        assert _by(rows, "HAR-J", h)[COL] == cell.DASH  # у точной статуса нет
    assert not [r for r in rows if r["модель"] == cell.HJ_SIMPLE and r["h"] == 22]
    assert _by(rows, "HAR-J", 22)[COL] == "нет"  # одна версия — статус в основной строке


def _mutant_rows(monkeypatch):
    src = textwrap.dedent(inspect.getsource(cell.rows))
    old = '"да" if cur <= goal else "нет", DASH, rel'
    assert old in src  # мутант применим: иначе боевой код изменился и тест слеп
    ns = dict(vars(cell))
    exec(src.replace(old, '"да" if best <= goal else "нет", DASH, rel'), ns)
    return ns["rows"]


def test_mutation_cell_status_by_exact_is_caught(monkeypatch):
    snap = _snap(EXACT, REC)
    mut = _mutant_rows(monkeypatch)(_Inp(), snap)
    assert [_by(mut, cell.HJ_SIMPLE, h)[COL] for h in (1, 5)] != [WANT[1], WANT[5]]  # мутант меняет статус
    assert cell.rows(_Inp(), snap) != mut


def _cells(exact_ok: bool):
    """Синтетические клетки HAR-J для свода: best/rec различны, achieved считает `cov.cells.build` — здесь задан по рекомендованной."""
    out = []
    for h in (1, 5):
        best, rec = (EXACT[h], REC[h])
        out.append(CC.Cell("HAR-J", h, GOAL[h], best, None, rec, f"HJR{h}", None, "", "", "", "", rec <= GOAL[h], 0, 14, f"HJR{h}, КЛ1", f"HJX{h}, КЛ1", "0,5"))
    return out


def _svod_rows(monkeypatch, cells):
    monkeypatch.setattr(cur.S, "rows", lambda cs, root=None: [{"модель": c.model, "h": c.h, "статус": "ст"} for c in cs])
    return cur.rows(cells)


def test_svod_status_is_by_recommended_in_simple_row(monkeypatch):
    rows = _svod_rows(monkeypatch, _cells(True))
    for h, w in WANT.items():
        simple = next(r for r in rows if r[0] == cur.HJ_SIMPLE and r[1] == h)
        main = next(r for r in rows if r[0] == "HAR-J" and r[1] == h)
        assert simple[7] == w and main[7] == cur.DASH
    assert cur.harj_problems(rows, _cells(True)) == []


def test_mutation_svod_status_by_exact_is_caught(monkeypatch):
    monkeypatch.setattr(cur, "_yes", lambda c: "да" if c.best <= c.target else "нет")
    rows = _svod_rows(monkeypatch, _cells(True))
    got = [next(r for r in rows if r[0] == cur.HJ_SIMPLE and r[1] == h)[7] for h in (1, 5)]
    assert got != [WANT[1], WANT[5]]  # статус по точной: на h1 «да» вместо «нет», на h5 «нет» вместо «да»
    assert got == ["да", "нет"]


def _fake_versions(model, h, vers, ni, goal):
    """Синтетика на входе боевой `build`: у HAR-J h1 точная проходит цель, рекомендованная нет; на h5 наоборот; остальные — обе проходят."""
    if model == "HAR-J" and h == 1:
        best, rec = goal - 0.05, goal + 0.05
    elif model == "HAR-J" and h == 5:
        best, rec = goal + 0.05, goal - 0.05
    else:
        best, rec = goal - 0.01, goal - 0.01
    return best, None, rec, f"{model}{h}", "пары нет"


def _build_with_fake(monkeypatch, mutant: bool):
    monkeypatch.setattr(CC, "_versions", _fake_versions)  # откат — монкипатчем, без утечки между тестами
    if not mutant:
        return CC.build(csrc.ROOT)
    src = inspect.getsource(CC.build)
    old = '"", rec <= tg, c, o.release'
    assert old in src  # мутант применим: иначе боевой код изменился и тест слеп
    ns = dict(vars(CC))  # копия глобалов с уже подменённой `_versions`; модуль CC не меняется
    exec(src.replace(old, '"", b <= tg, c, o.release'), ns)
    return ns["build"](csrc.ROOT)


def _harj_ach(cells):
    return {c.h: c.achieved for c in cells if c.model == "HAR-J"}


def test_build_achieved_by_recommended_on_synthetic_cells(monkeypatch):
    """Боевая `cov.cells.build` (не готовый `achieved`): h1 точная проходит, рекомендованная нет → «нет»; h5 наоборот → «да»."""
    got = _harj_ach(_build_with_fake(monkeypatch, False))
    assert got[1] is False and got[5] is True


def test_mutation_build_achieved_by_exact_is_caught(monkeypatch):
    """Мутант (г3): `achieved` по точной (`b <= tg`) — на синтетике h1 «да», h5 «нет»; тест выше на нём упал бы."""
    got = _harj_ach(_build_with_fake(monkeypatch, True))
    assert got[1] is True and got[5] is False
    assert got != _harj_ach(_build_with_fake(monkeypatch, False))


def test_real_cells_achieved_is_by_recommended():
    """Боевой `cov.cells.build` на данных: достигнута ⇔ рекомендованная ≤ цели (не точная)."""
    cells = CC.build(csrc.ROOT)
    harj = [c for c in cells if c.model == "HAR-J"]
    assert len(harj) == 3
    for c in harj:
        assert c.achieved == (c.rec <= c.target)
