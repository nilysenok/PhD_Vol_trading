"""HARJ-CENTR: подписи в текстах кругов (`VYBOR.md`, `REZULTAT.md`; не счётный модуль): число с достаточным числом знаков, расшифровка имени клетки, первая строка кругов «соседи, не отбор»,
справочная строка буквального применения правила, пояснение полного равенства по п. 4. Круги без выбора и круги отбора — `ct_vybor.BEZ_VYBORA`, `ct_vybor.OTBOR`; вход — таблица кругов и `comp` (`ct_sosedi`), не память счёта."""
from __future__ import annotations

from . import ct_sosedi as N, ct_spec as S, ct_vybor as V

EDGES = (1.0, 1.5, 2.0)  # границы планок, %


def f(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def fd(x: float, nd: int = 2) -> str:
    """D с `nd` знаками; если округление совпало бы с границей планки, хотя число её не достигает (1,99996 → «2,00»), — пять знаков."""
    if any(f(x, nd) == f(t, nd) and abs(x - t) > 1e-9 for t in EDGES):
        return f(x, 5)
    return f(x, nd)


def g(x: float) -> str:
    return f"{x:g}".replace(".", ",")


def scope(n: int) -> str:
    """По каким клеткам применяется правило в тексте круга n."""
    return f"кругов отбора {V.OTBOR[0]}–{V.OTBOR[-1]}" if n in V.BEZ_VYBORA else f"кругов 12–{n}"


def base_note(row: dict) -> str:
    return f" (= базовая {S.BASE_ID})" if N.key_of_row(row) == S.BASE_KEY else ""


def first_bez(n: int, sel: dict) -> str:
    """Первая строка текстов круга без выбора: кандидат — по правилу, из кругов отбора."""
    otbor = f"круги отбора {V.OTBOR[0]}–{V.OTBOR[-1]}"
    if sel["kand"] is None:
        return f"Круг {n} — соседи, не отбор: кандидата по правилу нет ({otbor}); базовая — {S.BASE_ID}"
    return f"Круг {n} — соседи, не отбор: кандидат по правилу — {sel['kand']['id']} ({otbor}); базовая — {S.BASE_ID}"


def rule_note(n: int) -> str:
    return (f"Правило применяется к клеткам кругов отбора {V.OTBOR[0]}–{V.OTBOR[-1]} (п. 5: «иначе — после круга 14»). Круг {n} — соседи, не отбор (карточка круга {n}, раздел «Правило»): "
            f"его клетки и клетки круга {'16' if n == 15 else '15'} кандидатом не становятся, какой бы ни была D.")


def reference(n: int, df, comp: dict, sel: dict) -> str | None:
    """Справочно: что назвало бы правило буквально вместе с клетками всех кругов ≤ n; силы не имеет."""
    lit = V.select(df, comp)["kand"]
    if lit is None or sel["kand"] is None:
        return None
    if lit["id"] == sel["kand"]["id"]:
        return f"Справочно: буквальное применение правила к кругам 12–{n} называет ту же клетку."
    kr = f"круга {n}" if n == V.BEZ_VYBORA[0] else f"кругов {V.BEZ_VYBORA[0]}–{n}"
    sm = N.summary(N.rows_of(N.key_of_row(lit), comp))
    return (f"Справочно (силы не имеет — карточка круга {n}, раздел «Правило»): буквальное применение правила вместе с клетками {kr} назвало бы {lit['id']}, "
            f"D = {fd(lit['D_%'], 3)} %, D_Б = {fd(lit['D_B_%'], 3)} %, планка {lit['planka']}; её соседи: посчитано {sm['poschitano']} из {sm['vsego']}, в ±2 % — {sm['v2']}, в ±3 % — {sm['v3']}; кандидат и базовая от этого не меняются.")


def tie_note(sel: dict, comp: dict) -> list:
    """Строка о полном равенстве по п. 4 (уточнение карточки круга 14: D до шести знаков, затем меньшее окно); пусто, если равных нет."""
    t = V.tied_with_first(sel, comp)
    if not t:
        return []
    w = lambda r: N.key_of_row(r)[2]  # noqa: E731
    names = " и ".join(f"{r['id']} (окно {w(r)} мес., D_Б {f(r['D_B_%'], 3)} %)" for r in t)
    return [f"Полное равенство по п. 4 правила (доля соседей в ±2 % и ±3 %, число лагов, число изменённых осей, D до шести знаков): {names}. "
            f"Разрешено уточнением карточки круга 14 («затем с меньшим окном»): выбрана {t[0]['id']} — окно {w(t[0])} мес.; D_Б на выбор не влияет."]


def legend(cid: str | None) -> list:
    """Расшифровка имени клетки на примере `cid` (K13.L6250.J2-5-10.W58.U150)."""
    if cid is None:
        return []
    k, lam, j, w, u = cid.split(".")
    return [f"Имя клетки на примере {cid}: {k} — круг {k[1:]}; {lam} — степень формы {g(int(lam[1:]) / 1e4)}; {j} — лаги скачка (J_t есть всегда; J0 — только J_t); {w} — окно оценки {int(w[1:])} мес.; "
            f"{u} — множитель верхней границы фильтра {g(int(u[1:]) / 100)}.", ""]
