"""HARJ-K5: таблицы выходов в `docs/plany/harj/K5/` (STUPENI.csv, TIKERY.csv, GODA.csv, KOEF.csv, FILTR.csv, SKAN.csv) и сборка всех выходов. Числа 12 новых клеток — из рядов `data/regen/gl3v/HARJ/K5/`, DEV.csv, FULL.csv;
числа 16 прежних клеток — из `K4/DEV.csv`, `K4/FULL.csv` (полная точность; в `K4/STUPENI.csv` те же числа с шестью знаками), остальные ступени круга 3 — строками «круг 3» из `K4/STUPENI.csv` (не пересчитаны).
`build()` — единственный путь от рядов к файлам: `--out` пишет его результат, `--check` сравнивает файлы с пересборкой и ничего не пишет."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.harj_h1 import metr
from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.harj_k4 import k4_spec as S4

from . import k5_filtr as F, k5_spec as S, k5_vybor as V

STATUS = "разработка; круг 5 (корневая форма по тикерам, окно оценки 5, 6, 7 лет, 12 клеток; обучение без дефектных пар); dev — дата цели ≤ 31.12.2021, full — 2017–2025 по дате прогноза, только ворота; выборка 2026 не открывалась"
YN = {True: "да", False: "нет"}
NAMES = ["b_d", "b_w", "b_m", "g1", "g2", "g3", "g4", "g5", "alpha"]
ALL = {**S.BY_ID, **{s.id: s for s in S.K3_OTHER}}
ORDER = list(ALL)  # порядок таблицы: 16 прежних клеток, 12 новых, затем остальные ступени круга 3


def f6(x):
    return "" if x is None or x != x else round(float(x), 6)


def read_table(name: str) -> pd.DataFrame:
    return pd.read_csv(S.DOCS / name, comment="#")


def frame(st, h: int, window: str) -> pd.DataFrame:
    d = pd.read_parquet(S.series_path(st, h, window))
    return d.assign(date=pd.to_datetime(d["date"]), tp=pd.to_datetime(d["tp"]))


def loaded(ids: list | None = None) -> dict:
    """Записанные ряды {(id, h, окно): кадр} для клеток решётки (по умолчанию) или названных ступеней; чего нет на диске — не загружается."""
    return {(i, h, w): frame(ALL[i], h, w) for i in (ids or list(S.BY_ID)) for h in S.HORIZONS for w in ("dev", "full") if S.series_path(ALL[i], h, w).exists()}


def prior() -> tuple:
    """Таблицы круга 4 (только чтение): DEV.csv, FULL.csv, STUPENI.csv (по id)."""
    rd = lambda n: pd.read_csv(S4.DOCS / n, comment="#")  # noqa: E731
    return rd("DEV.csv"), rd("FULL.csv"), rd("STUPENI.csv").set_index("id")


def table_grid(dev: pd.DataFrame, full: pd.DataFrame) -> dict:
    """Вход правила выбора для 28 клеток: допуск = допущены все три пары на dev и full. `dev`, `full` — прежние 16 клеток и новые 12 одним кадром."""
    t = {}
    for order, s in enumerate(S.LATTICE):
        d, f = dev[dev["id"] == s.id].set_index("h"), full[full["id"] == s.id].set_index("h")
        adm = bool(len(d) == 3 and len(f) == 3 and d["adm"].all() and f["adm"].all())
        t[s.id] = {"adm": adm, "dev": {h: float(d.loc[h, "m17_dev"]) for h in S.HORIZONS if h in d.index and d.loc[h, "adm"]},
                   "full": {h: float(f.loc[h, "m17_full"]) for h in S.HORIZONS if h in f.index and f.loc[h, "adm"]}, "param": s.param, "order": order, "tie": S.tie(s)}
    return t


def table_all(t28: dict, st4: pd.DataFrame) -> dict:
    """28 клеток и остальные ступени круга 3 (из `K4/STUPENI.csv`, шесть знаков; допущена — если есть все шесть чисел) — вход картин при пустом A."""
    t = dict(t28)
    for order, s in enumerate(S.K3_OTHER, start=len(S.LATTICE)):
        r = st4.loc[s.id]
        dev, full = {h: r[f"h{h}_М17_dev"] for h in S.HORIZONS}, {h: r[f"h{h}_М17_full"] for h in S.HORIZONS}
        t[s.id] = {"adm": all(pd.notna(v) for v in [*dev.values(), *full.values()]), "dev": {h: float(v) for h, v in dev.items()}, "full": {h: float(v) for h, v in full.items()}, "param": s.param, "order": order, "tie": S.tie(s)}
    return t


def selected_ids(sel: dict) -> dict:
    """{id: [метки]}: единая выбранная, либо лучшие по горизонтам (картина 1) и ступень картины 2."""
    out: dict = {}
    if sel["single"]:
        return {sel["single"]: ["единая"]}
    for h, v in sel["pic1"].items():
        if v["chosen"]:
            out.setdefault(v["chosen"], []).append(f"картина 1: h{h}")
    if sel["pic2"]["chosen"]:
        out.setdefault(sel["pic2"]["chosen"], []).append("картина 2")
    return out


def axes(s) -> dict:
    return {"скачков": s.nj, "окно_оценки": f"{s.window} г." if s.window else "расширяющееся", "окна_компонент": "непересекающиеся" if s.nov else "пересекающиеся"}


def source(sid: str, st4: pd.DataFrame) -> str:
    return "круг 5" if S.is_k5(ALL[sid]) else st4.loc[sid, "источник"]


def stupeni(t_all: dict, sel: dict, ser: dict, st4: pd.DataFrame) -> pd.DataFrame:
    """Все 28 клеток корневой решётки и остальные ступени круга 3 строками «круг 3»; по каждому h — М17 dev и full, отклонение, коридор, среднее девяти годовых, замен фильтром (dev, full)."""
    chosen, rows = selected_ids(sel), []
    for sid in ORDER:
        s, t = ALL[sid], t_all[sid]
        r = {"ступень": s.n, "id": sid, "источник": source(sid, st4), **axes(s), "параметров_на_тикер": s.param}
        for h in S.HORIZONS:
            qd, qf = t["dev"].get(h), t["full"].get(h)
            r[f"h{h}_М17_dev"], r[f"h{h}_М17_full"] = f6(qd), f6(qf)
            r[f"h{h}_откл_от_цели_%"] = f6(100 * (qf - S.TARGET[h]) / S.TARGET[h]) if qf is not None else ""
            r[f"h{h}_в_коридоре"] = YN[V.in_corridor(h, qf)] if qf is not None else ""
            r[f"h{h}_среднее_9_годовых"] = f6(metr.by_year_tables(ser[(sid, h, "full")], "full")["M17_mean_of_years"]) if (sid, h, "full") in ser else st4.loc[sid, f"h{h}_среднее_9_годовых"]
            for w in ("dev", "full"):
                r[f"h{h}_замен_{w}"] = int(ser[(sid, h, w)]["repl"].sum()) if (sid, h, w) in ser else ""
        full_ok = len(t["full"]) == 3 and t["adm"]
        r["в_коридоре_на_всех_трёх"] = YN[full_ok and all(V.in_corridor(h, t["full"][h]) for h in S.HORIZONS)]
        r["ключ_dev_R"] = f6(V.r_key(t["dev"])) if len(t["dev"]) == 3 else ""
        r["выбрана"] = ", ".join(chosen.get(sid, []))
        if all((sid, h, "dev") in ser for h in S.HORIZONS):
            r["n_train_min"] = int(min(ser[(sid, h, "dev")]["n_train"].min() for h in S.HORIZONS))
            r["замен_фильтром"] = int(sum(ser[(sid, h, w)]["repl"].sum() for h in S.HORIZONS for w in ("dev", "full") if (sid, h, w) in ser))
        else:
            r["n_train_min"], r["замен_фильтром"] = st4.loc[sid, "n_train_min"], st4.loc[sid, "замен_фильтром"]
        rows.append(r)
    return pd.DataFrame(rows)


def tikery(chosen: dict, ser: dict) -> pd.DataFrame:
    rows = []
    for sid, tags in chosen.items():
        for h in S.HORIZONS:
            q = {w: m17.per_ticker(metr.losses({"a": ser[(sid, h, w)]}, w), ["a"], metr.YEARS[w])["a"] for w in ("full", "dev")}
            for tk in S.TICKERS:
                rows.append({"выбор": "; ".join(tags), "ступень": ALL[sid].n, "id": sid, "h": h, "бумага": tk, "QLIKE_full": f6(q["full"][tk]), "QLIKE_dev": f6(q["dev"][tk])})
    return pd.DataFrame(rows)


def goda(chosen: dict, ser: dict) -> pd.DataFrame:
    rows = []
    for sid, tags in chosen.items():
        for h in S.HORIZONS:
            tb, base = metr.by_year_tables(ser[(sid, h, "full")], "full"), {"выбор": "; ".join(tags), "ступень": ALL[sid].n, "id": sid, "h": h}
            for y in S.FULL_YEARS:
                rows.append({**base, "год": y, "М17_года_по_бумагам": f6(tb["M17_year"].get(y)), "пул_года_таблица_3_2": f6(tb["pooled_year"].get(y)), "бумаг": int(tb["n_tickers"].get(y, 0)),
                             "цель_2019": S.GOAL_2019[h] if y == 2019 else ""})
            rows.append({**base, "год": "итог", "М17_года_по_бумагам": f6(tb["M17_window"]), "пул_года_таблица_3_2": f6(tb["D1"]), "бумаг": 17,
                         "цель_2019": f"среднее девяти годовых М17 {f6(tb['M17_mean_of_years'])}; строк {tb['n_rows']}"})
    return pd.DataFrame(rows)


def koef(chosen: dict) -> pd.DataFrame:
    """Коэффициенты по бумаге и якорю; сумма наклонов d + w + m и доля отрицательных наклонов среди трёх (строки «ИТОГО» — средние по бумагам и якорям)."""
    rows = []
    for sid in chosen:
        st = ALL[sid]
        for h in S.HORIZONS:
            info, part = json.loads(S.info_path(st, h, "full").read_text(encoding="utf-8")), []
            names = NAMES[:3 + st.nj] + ["alpha"]
            for a, per in info.items():
                for tk in S.TICKERS:
                    m = per[tk]
                    b = dict(zip(names, m["coef"]))
                    sl = [b["b_d"], b["b_w"], b["b_m"]]
                    part.append({"ступень": st.n, "id": sid, "h": h, "бумага": tk, "якорь": int(a), **{n: f6(b.get(n)) for n in NAMES}, "сумма_наклонов": f6(sum(sl)), "доля_отриц_наклонов": f6(sum(x < 0 for x in sl) / 3),
                                 "n_train": m["n"], "cond": f6(m["cond"])})
            df = pd.DataFrame(part)
            rows += part + [{"ступень": st.n, "id": sid, "h": h, "бумага": "ИТОГО (среднее по бумагам и якорям)", "якорь": "", "сумма_наклонов": f6(df["сумма_наклонов"].mean()), "доля_отриц_наклонов": f6(df["доля_отриц_наклонов"].mean())}]
    return pd.DataFrame(rows, columns=["ступень", "id", "h", "бумага", "якорь", *NAMES, "сумма_наклонов", "доля_отриц_наклонов", "n_train", "cond"])


def filtr(sel: dict, chosen: dict) -> pd.DataFrame:
    """FILTR.csv: выбранная (или лучшие картин) и каждая клетка из A; пересчёт тем же движком (`k5_filtr`)."""
    p, rows = D.load_panel("full"), []
    roles = {**{i: "в A" for i in sel["A"]}, **{i: "выбрана: " + "; ".join(t) for i, t in chosen.items()}}
    for sid, role in roles.items():
        rows += F.rows(sid, role, ALL[sid], p)
    cols = ["id", "роль", "h", "год", "замен", "из_них_ŷ_больше_0", "из_них_ŷ_не_больше_0", "М17_full_с_фильтром", "М17_full_без_замен_ŷ>0", "разность"]
    return pd.DataFrame(rows, columns=cols)


def csv_text(df: pd.DataFrame, sha: dict) -> str:
    return f"# статус: {STATUS}\n# код {sha['code'][:16]}; карточка {sha['card'][:16]}; входы {sha['inputs'][:16]}\n" + df.to_csv(index=False)


def build(sha_inputs: str | None = None) -> dict:
    """Все выходы как {имя файла: текст} и вход текстов (VYBOR.md, REZULTAT.md собирает `k5_tekst`)."""
    from . import k5_tekst as T  # noqa: PLC0415

    dev4, full4, st4 = prior()
    dev, full = read_table("DEV.csv"), read_table("FULL.csv")
    t28 = table_grid(pd.concat([dev4, dev], ignore_index=True), pd.concat([full4, full], ignore_index=True))
    t_all = table_all(t28, st4)
    sel = V.select(t28, t_all)
    chosen = selected_ids(sel)
    ser = {**loaded(), **loaded(list(chosen))}
    sha = {"code": S.code_sha(), "card": S.card_sha(), "inputs": sha_inputs or S.inputs_sha()}
    files = {"STUPENI.csv": csv_text(stupeni(t_all, sel, ser, st4), sha), "TIKERY.csv": csv_text(tikery(chosen, ser), sha), "GODA.csv": csv_text(goda(chosen, ser), sha),
             "KOEF.csv": csv_text(koef(chosen), sha), "FILTR.csv": csv_text(filtr(sel, chosen), sha)}
    return {"files": files, "sel": sel, "chosen": chosen, "t28": t28, "t_all": t_all, "text": T.rezultat(dev, full, sel, chosen, ser, t28, files["FILTR.csv"]), "dev": dev, "full": full}


def cmd_out() -> list:
    from . import k5_tekst as T  # noqa: PLC0415

    if (S.DOCS / "VYBOR.md").exists():
        raise SystemExit("VYBOR.md уже записан (не перезаписывается)")
    b = build()
    S.DOCS.mkdir(parents=True, exist_ok=True)
    (S.DOCS / "VYBOR.md").write_text(T.vybor(b["sel"], b["t28"], b["t_all"], T.now()), encoding="utf-8")  # выбор записывается раньше таблиц
    for n, text in b["files"].items():
        (S.DOCS / n).write_text(text, encoding="utf-8")
    (S.DOCS / "REZULTAT.md").write_text(b["text"], encoding="utf-8")
    return [b["text"].splitlines()[0]]


def check() -> list:
    """Только чтение: файлы выходов совпадают с пересборкой из рядов (VYBOR.md — кроме строки времени записи)."""
    from . import k5_tekst as T  # noqa: PLC0415

    if not (S.DOCS / "FULL.csv").exists() or not (S.DOCS / "VYBOR.md").exists():
        return []
    b, bad = build(), []
    for n, text in {**b["files"], "REZULTAT.md": b["text"]}.items():
        if not (S.DOCS / n).exists() or (S.DOCS / n).read_text(encoding="utf-8") != text:
            bad.append(f"{n}: не совпадает с пересборкой")
    cur = (S.DOCS / "VYBOR.md").read_text(encoding="utf-8")
    if cur != T.vybor(b["sel"], b["t28"], b["t_all"], T.time_of(cur)):
        bad.append("VYBOR.md: не совпадает с пересборкой")
    return bad
