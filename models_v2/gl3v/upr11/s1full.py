"""UPR11, лист П1 (толкование (141)): ворота (2) правила (138) для простой HAR-J h5 — М17 full ≤ цели (0,740). Выбор уже сделан на dev (S1); full — ворота, не выбор.
Лестница: S1; не прошла — P1; не прошла — R2; следующая считается, только если предыдущая не прошла. Ряды dev и full каждой посчитанной ступени — в `data/regen/gl3v/UPR11/` (окно в имени, № 223 а).
Все числа отчёта `S1_FULL.md` читаются из записанных рядов, решений `decisions_HJ5.json` и рядов ссылок; `--write` считает и пишет (готовое не перезаписывается, № 214), `--check` только читает."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict

import pandas as pd

from models_v2.gl3v.common import fix_h_s2 as S2
from models_v2.gl3v.stat import core, series as sser
from models_v2.gl3v.upr8 import evalr as E

from . import gates, harj, lad, spec as S

CELL, H = "HJ5", 5
LADDER = ("S1", "P1", "R2")
STAGES = ("dev", "full")
TOL = 1e-6
FIX_H5 = S.ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json"
NAMES = {"base": "T1S7.h5.Z.E2P6 (+КЛ1)", "exact": "T1c10.E1 (+КЛ1), точная HAR-J h5 (FIX_h5.json)", "C1": "UPR11.HJ5.C1 (принятая R13)"}


def out_path():
    return S.DOCS / "S1_FULL.md"


def dec() -> dict:
    return json.loads(lad.dec_path(CELL).read_text())


def step_of(d: dict, k: str) -> dict:
    return next(s for s in d["steps"] if s["id"] == S.rid(CELL, k))


def walk(order, full_of, target: float) -> dict:
    """Ворота (2) по лестнице: у каждой ступени считается full (`full_of(k)` -> М17 full); следующая — только если предыдущая не прошла. {"winner", "tried"}."""
    tried = []
    for k in order:
        m = float(full_of(k))
        ok = gates.full_ok(m, target)
        tried.append({"id": S.rid(CELL, k), "m17_full": m, "ok": ok})
        if ok:
            return {"winner": S.rid(CELL, k), "tried": tried}
    return {"winner": None, "tried": tried}


def m17_of(fr, stage: str) -> float:
    return S2._checks([fr], H, "KL0")[stage]["M17"]


def read_series(k: str, stage: str):
    return sser.read_frame(S.series_path(CELL, k, stage))


def _stage_series(d: dict, k: str) -> dict:
    """Ряды dev и full ступени k: тот же движок и КЛ, что дали решение; dev сверяется с решением до записи."""
    st = step_of(d, k)
    lad.need_registered(CELL, k)
    cfg = S.cfg_of(CELL, st["steps"])
    raw = {s: harj.series_of(cfg, s) for s in STAGES}
    pick, _, fin_dev = lad.kl_pick(raw["dev"], H, S.kls_of(cfg))
    if pick != st["kl"] or abs(m17_of(fin_dev, "dev") - st["m17_dev"]) > TOL:
        raise SystemExit(f"{st['id']}: dev не совпал с решением (КЛ {pick}, М17 {m17_of(fin_dev, 'dev'):.6f} против {st['m17_dev']:.6f})")
    return {"dev": fin_dev, "full": E.kl_of_full(CELL, raw["full"], st["kl"])[0], "cfg": cfg, "id": st["id"]}


def write_series(k: str, fr: dict) -> list:
    ps = [S.series_path(CELL, k, s) for s in STAGES]
    if any(p.exists() for p in ps):
        raise SystemExit(f"ряд {S.rid(CELL, k)} уже записан (не перезаписывается)")
    S.OUT.mkdir(parents=True, exist_ok=True)
    meta = {"id": S.rid(CELL, k), "code_sha": S.code_sha(), "cfg": asdict(fr["cfg"]), "kl": step_of(dec(), k)["kl"], "files_by_window": {s: p.name for s, p in zip(STAGES, ps)},
            "note": "лист П1 (141): ворота full; окно dev — t⁺ ≤ 31.12.2021, full — 2017–2025; КЛ выбрана на dev"}
    for s, p in zip(STAGES, ps):
        fr[s].to_parquet(p, index=False)
        p.with_suffix(".json").write_text(json.dumps({**meta, "stage": s, "n_rows": len(fr[s])}, indent=1, sort_keys=True, ensure_ascii=False))
    return [str(p) for p in ps]


def run_ladder() -> dict:
    """Считает ступени по порядку до первой прошедшей ворота; ряды пишутся после расчёта обеих окон ступени."""
    d, store = dec(), {}

    def full_of(k: str) -> float:
        store[k] = _stage_series(d, k)
        write_series(k, store[k])
        return m17_of(store[k]["full"], "full")

    return walk(LADDER, full_of, d["target"])


# ---- числа отчёта: только из записанных файлов ---------------------------------------------------------------------------------------------------------------------
def tried_stages() -> list:
    return [k for k in LADDER if S.series_path(CELL, k, "full").exists()]


def vs(fin: dict, ref: dict) -> dict:
    """Ряд против ссылки: dev (потеря, М17), full (потеря, DM p, кризис), 2022–2025 (М17, потеря, DM p)."""
    dev = lad.compare_dev([fin["dev"]], [ref["dev"]], H)
    L = core.pair_losses([fin["full"]], [ref["full"]], H, "full")
    full = E.compare_full([fin["full"]], [ref["full"]], H)
    return {"dev": dev, "full": full, "add": E.compare_add(L, H)}


def refs() -> dict:
    return {"base": {"dev": E.ref_frames(CELL, "base")[0], "full": E.ref_frames(CELL, "base", "full")[0]},
            "exact": {"dev": E.ref_frames(CELL, "exact")[0], "full": E.ref_frames(CELL, "exact", "full")[0]},
            "C1": {"dev": read_series("C1", "dev"), "full": read_series("C1", "full")}}


def exact_params() -> int:
    v = next(x for x in json.loads(FIX_H5.read_text())["versions"] if x.get("role") == "exact")
    return int(v["n_inputs"]) + 1  # входы модели + слой КЛ


def numbers() -> dict:
    d, R = dec(), refs()
    out = {"target": d["target"], "stages": {}, "refs": {}}
    for k in tried_stages():
        fin = {s: read_series(k, s) for s in STAGES}
        out["stages"][k] = {"m17": {s: m17_of(fin[s], s) for s in STAGES}, "vs": {n: vs(fin, R[n]) for n in R}, "dec": step_of(d, k)}
    out["refs"] = {n: {"dev": m17_of(R[n]["dev"], "dev"), "full": m17_of(R[n]["full"], "full")} for n in R}
    out["c1"] = step_of(d, "C1")
    out["base_cx"] = d["base"]["cx"]
    return out


def tried_list(nm: dict) -> list:
    return [{"id": S.rid(CELL, k), "m17_full": v["m17"]["full"], "ok": gates.full_ok(v["m17"]["full"], nm["target"])} for k, v in nm["stages"].items()]


def check() -> list:
    """Только чтение: имя несёт окно, dev-ряд совпадает с решением, в dev нет t⁺ после 31.12.2021, порядок лестницы, следующая ступень — только после непрошедшей."""
    bad, d = [], dec()
    ks = tried_stages()
    if not ks:
        return ["нет посчитанных ступеней лестницы"]
    if ks != list(LADDER[:len(ks)]):
        bad.append(f"посчитаны не по порядку лестницы: {ks}")
    for k in ks:
        for s in STAGES:
            p = S.series_path(CELL, k, s)
            if f".{s}." not in p.name:
                bad.append(f"{p.name}: нет окна в имени")
            if not p.exists():
                bad.append(f"нет файла {p.name}")
        if bad:
            return bad
        if pd.to_datetime(pd.read_parquet(S.series_path(CELL, k, "dev"))["tp"]).max() > lad.DEV_END:
            bad.append(f"{k}: в dev-ряду цель позже 31.12.2021")
        m = m17_of(read_series(k, "dev"), "dev")
        if abs(m - step_of(d, k)["m17_dev"]) > TOL:
            bad.append(f"{k}: М17 dev {m:.6f} против решения {step_of(d, k)['m17_dev']:.6f}")
    t = tried_list({"target": d["target"], "stages": {k: {"m17": {"full": m17_of(read_series(k, "full"), "full")}} for k in ks}})
    if any(x["ok"] for x in t[:-1]):
        bad.append("следующая ступень посчитана после прошедшей ворота")
    if not t[-1]["ok"] and len(ks) < len(LADDER):
        bad.append("последняя посчитанная ступень не прошла ворота, а лестница не доведена")
    return bad


# ---- отчёт -----------------------------------------------------------------------------------------------------------------------------------------------------------
def f4(x) -> str:
    return f"{x:.4f}"


def cx_row(c: dict) -> str:
    return f"{c['params']} / {c['estimates']} / {c['reest']} / {c['window']}"


def build() -> str:
    nm, d = numbers(), dec()
    t, tgt = tried_list(nm), nm["target"]
    win = next((x for x in t if x["ok"]), None)
    L = ["# S1_FULL — ворота full для простой HAR-J h5 (лист П1, толкование (141))", "",
         "Статус: **разработка; full — ворота, не выбор**. Выбор S1 сделан на dev (t⁺ ≤ 31.12.2021) до счёта full (толкование (141)); числа full и 2022–2025 — просмотр (71), на выбор не влияют. Ряды: `data/regen/gl3v/UPR11/UPR11.HJ5.<ступень>.dev|full.parquet`. FIX не менялся и не заморожен.", "",
         "## 1. Решение по воротам", ""]
    for x in t:
        L.append(f"- `{x['id']}`: М17 full {f4(x['m17_full'])} при цели {tgt} — ворота (2) {'пройдены' if x['ok'] else 'НЕ пройдены'}.")
    L += ["", (f"**Решение: ворота пройдены у `{win['id']}`** (ступени после неё не считались)." if win else "**Решение: ворота не пройдены ни у одной ступени лестницы S1 → P1 → R2** — требует решения владельца (передача, не «готово»)."), ""]
    L += ["## 2. Таблица: М17 и сложность", "", "М17 — по ряду с КЛ ступени, окна dev (t⁺ ≤ 2021), full (2017–2025), 2022–2025 (вне окна выбора, просмотр). Сложность: параметры / оценки за dev (параметры × переоценки) / переоценок за dev / окно признаков, дней.", "",
          "| Ряд | М17 dev | М17 full | М17 2022–2025 | Кризис 2022-02…03 против базы, % | Параметры / оценки / переоценки / окно | Переоценка | КЛ |", "|---|---|---|---|---|---|---|---|"]
    first = next(iter(nm["stages"].values()))
    for k, v in nm["stages"].items():
        c, s = v["dec"], v["vs"]["base"]
        L.append(f"| **{c['id']}** | {f4(v['m17']['dev'])} | {f4(v['m17']['full'])} | {f4(s['add']['m17_cand'])} | {s['full']['crisis'].get('2022-02…03'):+.2f} | {cx_row(c['cx'])} | {'раз в 2 года' if c['cfg']['k'] == 2 else 'раз в год'} | {c['kl']} |")
    c1 = nm["c1"]
    s = first["vs"]["C1"]
    L.append(f"| {c1['id']} (C1) | {f4(nm['refs']['C1']['dev'])} | {f4(nm['refs']['C1']['full'])} | {f4(s['add']['m17_ref'])} | — | {cx_row(c1['cx'])} | один раз на старте | {c1['kl']} |")
    b, bs = nm["base_cx"], first["vs"]["base"]
    L.append(f"| {NAMES['base']} | {f4(nm['refs']['base']['dev'])} | {f4(nm['refs']['base']['full'])} | {f4(bs['add']['m17_ref'])} | — | {cx_row(b)} | раз в год | KL1 |")
    es = first["vs"]["exact"]
    L.append(f"| {NAMES['exact']} | {f4(nm['refs']['exact']['dev'])} | {f4(nm['refs']['exact']['full'])} | {f4(es['add']['m17_ref'])} | — | {exact_params()} / — / — / 22 | раз в год | KL1 |")
    L += ["", "## 3. Потеря М17 и значимость (кандидат против ссылки)", "",
          "Потеря = (М17 кандидата / М17 ссылки − 1), % (положительная — кандидат хуже). DM p — односторонний, «кандидат лучше ссылки» (`stat.core.dm_m17`), без поправки на множественность: строка доказательства, не критерий (127). Ссылка «прежняя простая» — база `T1S7.h5.Z.E2P6` (+КЛ1), которую упрощение заменяет по (138); C1 — простая версия R13.", "",
          "| Ступень | Ссылка | Потеря dev, % | Потеря full, % | DM p full | Потеря 2022–2025, % | DM p 2022–2025 |", "|---|---|---|---|---|---|---|"]
    for k, v in nm["stages"].items():
        for n in ("base", "C1", "exact"):
            r = v["vs"][n]
            L.append(f"| {v['dec']['id']} | {NAMES[n]} | {r['dev']['loss_pct']:+.2f} | {r['full']['loss_pct']:+.2f} | {r['full']['dm_p1']:.3f} | {r['add']['loss_pct']:+.2f} | {r['add']['dm_p1']:.3f} |")
    L += ["", "## 4. Переоценки и оценки", ""]
    for k, v in nm["stages"].items():
        c = v["dec"]["cx"]
        L.append(f"- `{v['dec']['id']}`: {c['params']} параметров (наклоны {c['slopes']} с учётом скачка, свободных членов {c['per_ticker']}, σ̂² {c['sig']}), переоценок за dev {c['reest']}, за full {c['reest_full']}, оценок за dev {c['estimates']} (база: {nm['base_cx']['estimates']}; C1: {c1['cx']['estimates']}), окно признаков {c['window']} дн.")
    L += ["", "## 5. Воспроизведение", "",
          "- `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 -m models_v2.gl3v.upr11.s1full --check`", "- `python3 -m pytest tests/test_gl3v_upr11_s1full.py -q`", "",
          f"sha решений `{lad.dec_path(CELL).name}` и кода листа печатаются проверкой `--check` пересборкой; sha кода серии (счёт dev) `{d['code_sha'][:16]}`, текущий sha кода серии `{S.code_sha()[:16]}`.", ""]
    return "\n".join(L)


def main(argv: list) -> int:
    if argv == ["--write"]:
        run_ladder()
        txt, p = build(), out_path()
        if p.exists() and p.read_text() != txt:
            print("S1_FULL.md уже записан с другим содержимым — перезапись запрещена", file=sys.stderr)
            return 1
        p.write_text(txt)
        return 0
    if argv == ["--write-report"]:  # только отчёт из уже записанных рядов
        txt, p = build(), out_path()
        if p.exists() and p.read_text() != txt:
            print("S1_FULL.md уже записан с другим содержимым — перезапись запрещена", file=sys.stderr)
            return 1
        p.write_text(txt)
        return 0
    if argv == ["--check"]:
        bad = check()
        if not bad and not (out_path().exists() and out_path().read_text() == build()):
            bad = ["S1_FULL.md расходится с пересборкой"]
        print("\n".join(bad) if bad else "S1_FULL: ряды, ворота и отчёт совпадают с пересборкой: ok")
        return 1 if bad else 0
    print("использование: --write | --write-report | --check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
