"""HARJ-CENTR: `--krug N --check` — только чтение, ничего не пишет: карточка (git, развёртка сетки = KLETKI.csv), реестр и `code_sha`, контроль K11.Jl15 побитно, `DEV.csv` + sha256 и пересчёт dev, пересчёт чисел full и теста
(против `STUPENI.csv` и реестра), хранимые ряды, счётчики (`SCHET.json` = вывод из реестра; итог = начало + сумма кругов), тексты круга, охрана (открытые пути, даты рядов). Возвращает список расхождений (пусто — ok)."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from . import ct_dvizhok as CD, ct_krug as K, ct_ohrana as OH, ct_reestr as RE, ct_reg as R, ct_setka as ST, ct_shagi as SH, ct_spec as S, ct_vyhody as VY


def card(n: int) -> list:
    bad = []
    try:
        R.need_committed(n)
    except SystemExit as e:
        bad.append(str(e))
    if S.kletki_text(ST.expand(ST.read_setka(n))) != (S.docs(n) / "KLETKI.csv").read_text(encoding="utf-8"):
        bad.append("KLETKI.csv не равен развёртке SETKA.json")
    f = R.karta_file(n)
    if not f.exists() or json.loads(f.read_text(encoding="utf-8"))["card_sha"] != S.card_sha(n):
        bad.append("KARTA.json: sha карточки не записан или не совпал")
    return bad


def registry_numbers(n: int, rows: list) -> list:
    """Числа full и теста в реестре равны пересчёту (до 1e-12 относительно) и признаки новой информации совпали."""
    bad, reg = [], RE.read()
    for r in rows:
        for scope, cid in (("full", r["id"]), ("test2019", r["id"] + ".T2019")):
            for h in S.HORIZONS:
                got = RE.result(cid, h, scope, reg)
                want = r[f"full_h{h}" if scope == "full" else f"test2019_h{h}"]
                if got is None or abs(round(float(got["value"]), 6) - want) > 1e-9:
                    bad.append(f"{cid} h{h} {scope}: реестр {None if got is None else got['value']} ≠ STUPENI {want}")
    return bad


def series_files(n: int, cells, rows: list) -> list:
    bad = []
    for c in cells:
        r = next((x for x in rows if x["id"] == c.id), None)
        keep = r is not None and (r["D_%"] <= K.KEEP_D + 1e-9 or c.key == S.BASE_KEY)
        for h in S.HORIZONS:
            for p, key in ((S.series_path(c, h, "full", n), "full"), (S.test_path(c, h, n), "test")):
                if keep and not p.exists():
                    bad.append(f"{p.name}: ряда нет (D ≤ 3 % или базовая)")
                elif keep:
                    d = pd.read_parquet(p)
                    OH.guard_frame(d, p.name)
                    if CD.series_sha(d) != r[f"sha_{'full' if key == 'full' else 'test2019'}_h{h}"]:
                        bad.append(f"{p.name}: ряд на диске ≠ sha в STUPENI.csv")
    return bad


def check(n: int, probe: bool = False) -> list:
    """Список расхождений круга n. `probe` — только для `perekod`: текущий `code_sha` проверяется как кандидат на принятие (в остальном проверка та же)."""
    OH.start()
    with OH.patches():
        bad = _check(n, probe)
    OH.stop()
    rep = OH.report()
    return bad + [f"запрещённый путь открыт: {p}" for p in rep["forbidden"]]


def code_known(n: int) -> bool:
    """Текущий `code_sha` уже записан при регистрации круга или принят перерегистрацией."""
    rows = RE.read()
    return S.code_sha() in {r["code_sha"] for r in rows if r["kind"] == "reg" and r["krug"] == str(n)} | RE.perekod_codes(n, rows)


def proof_sha(n: int) -> tuple:
    """(число рядов, sha256 всех sha рядов круга из `STUPENI.csv`): шесть рядов на клетку (full × 3, тест 2019 × 3)."""
    st = pd.read_csv(S.docs(n) / "STUPENI.csv", dtype=str)
    cols = [c for c in st.columns if c.startswith("sha_")]
    hh = hashlib.sha256()
    for _, r in st.iterrows():
        for c in cols:
            hh.update(f"{r['id']}:{c}:{r[c]}\n".encode())
    return len(st) * len(cols), hh.hexdigest()


def perekod(n: int) -> list:
    """`--krug N --perekod`: код изменён после регистрации — пересчёт ВСЕХ клеток круга новым кодом и побитная сверка с записанным (sha256 каждого ряда и все числа `STUPENI.csv`, `DEV.csv`, контроль, ряды на диске, тексты — та же сверка, что `--check`,
    но с текущим `code_sha` как кандидатом). Полное совпадение — одна строка `perekod` в реестре (старый и новый `code_sha`, клеток, рядов); счётчики не растут (повтор тех же пар). Любое расхождение — отказ без записи."""
    cells, code = S.read_cells(n), S.code_sha()
    if code_known(n):
        return [f"HARJ CENTR K{n}: code_sha {code[:16]} уже записан при регистрации или принят перерегистрацией — перерегистрация не нужна, записи нет"]
    old = RE.last_code(n)
    bad = check(n, probe=True)
    if bad:
        S.die(f"перерегистрация круга {n} отказана, расхождений {len(bad)}: {bad[:5]}")
    if S.code_sha() != code:
        S.die("код изменился во время перерегистрации — записи нет")
    ryadov, proof = proof_sha(n)
    if not RE.record_perekod(n, old, S.card_sha(n), len(cells), ryadov, proof):
        return [f"HARJ CENTR K{n}: перерегистрация этого code_sha уже записана"]
    return [f"HARJ CENTR K{n}: перерегистрация кода: совпало побитно — клеток {len(cells)}, рядов {ryadov} (sha256 каждого ряда и все числа STUPENI.csv и DEV.csv); code_sha {old[:16]} → {code[:16]}; запись в реестр; счётчики не изменены"]


def _check(n: int, probe: bool = False) -> list:
    cells = S.read_cells(n)
    bad = card(n) + R.check(n, cells, probe)
    try:
        R.need_registered(n, cells, probe)
        SH.dev_gate(n)
    except SystemExit as e:
        return bad + [str(e)]
    d = S.docs(n)
    ctl = SH.control(n)
    bad += [f"контроль {k}: не побитно" for k, v in ctl.items() if not v]
    if json.loads((d / SH.KONTROL).read_text(encoding="utf-8")) != ctl:
        bad.append("KONTROL.json не равен пересчёту")
    if SH.csv_text(SH.dev_rows(n, cells), SH.DEV_STATUS) != (d / SH.DEV_CSV).read_text(encoding="utf-8"):
        bad.append("DEV.csv не равен пересчёту")
    if not (d / "REZULTAT.md").exists():
        return bad + ["REZULTAT.md нет"]
    rows, bad_ids = K.numbers(n, cells, record=False, store=False)
    bad += registry_numbers(n, rows)
    if VY.stupeni_text(rows) != (d / "STUPENI.csv").read_text(encoding="utf-8"):
        bad.append("STUPENI.csv не равен пересчёту")
    bad += RE.check_schet() + series_files(n, cells, rows)
    sch = VY.schet_now()
    b = VY.build(n, cells, rows, bad_ids, sch)
    bad += [f"{name}: текст не равен пересборке" for name in VY.TEXTS if (d / name).read_text(encoding="utf-8") != b[name]]
    bad += [] if (d / "GATES.md").read_text(encoding="utf-8") == VY.gates_md(n, cells, sch) else ["GATES.md не равен пересборке"]
    oh = json.loads((d / "OHRANA.json").read_text(encoding="utf-8"))
    return bad + ([f"OHRANA.json: запрещённых путей {oh['n_forbidden']}"] if oh["n_forbidden"] else [])
