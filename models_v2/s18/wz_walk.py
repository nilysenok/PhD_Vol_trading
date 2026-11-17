"""W11-Z, помесячный проход (карточка `docs/otchety/harj_struct/W11/Z/CARD.md`, разд. 2–6; сопоставимость — `W11/Z/DIFF.md`; эквивалентность Б ≡ ws1c — `W10/Z/DIFF.md`; Ж-290):
фактическая процедура W8-S1c, применённая к основе W1-A. Новым методом не называется.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Тонкая обёртка без правки замороженных модулей: `ws_walk.walk(·, "ws1c")` над кадром `wu_walk.over_a` (F0 := F_A — сохранённый W1-A1, FR — S-RCK справочно).
Цель обучения (`ws_model.obj_c`): β̂ = argmin mean_T[U e^{−l} + l] + Σ λ_j β_j², l = X₁β − ln mean_T e^{X₁β}, U = RV/F_A, X₁ = [z̃, z̃²/sd_T], λ = (0,25×3; 0,5×3);
ln F = ln F_A + clip(X₁β̂; min_T, max_T) − ln mean_T e^{X₁β̂} (`ws_model.final`), k_T не применяется. Старты — правило ws1c над основой A: наклоны Q1 (`wq_model.fit_point` над F_A) того же месяца, затем 0.
Те же склад K `wk-1`, z̃, пул (t⁺ ≤ D), T, маска, включение 630, что у W9-U1n. До включения и в строках маски F = F_A копией.
Ряды (`VARS`, регистрируются): wz1 — W11-S1cA (main); wz1e — W11-S1cAe (ctrl: x — состояние сессии на 252 сессии склада раньше, без переноса, маска K1e) —
тот же вызов над кадром, где ключи Z["main"], masks["main"] заменены на Z["shift"], masks["shift"] (`frame_for`).
Публичное API: `VARS`, `OUT`, `PRE_NULL`, `PRE_RED`, `EXTRA`; `spec(var)`; `reg_spec(var)`; `frame_for(D, var)`; `walk(D, var, pool=None) -> list`; `assemble(D, var, parts) -> DataFrame`;
`syn_frame() -> dict` (кадр без реальной RV: rck по колонкам d, t_plus, F; rv = NaN); `run(var)` — только после регистрации (`w1_reg.require("Z", id)` первой строкой), отказ при существующем выходе;
`check()` — только чтение.
Запуск: python3 -W ignore -m models_v2.s18.wz_walk --run wz1|wz1e | --check"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_syn as KS  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import ws_syn as SS  # noqa: E402
from models_v2.s18 import ws_walk as SW  # noqa: E402
from models_v2.s18 import wu_walk as UW  # noqa: E402

OUT = WKD.ROOT / "data/regen/harj_struct/W11/Z"
PROC = "ws1c"                               # процедура W8-S1c (`ws_walk.VARS`), без правки
PRE_NULL, PRE_RED = 72300, 72301           # seeds разработки (`W11/Z/SEEDS.md`) — `--check` до записи рядов
RCK_COLS = ["d", "t_plus", "F"]
VARS = {
    "wz1": dict(id="W11-S1cA", z="main"),
    "wz1e": dict(id="W11-S1cAe", z="shift"),
}
EXTRA = ["fit_start", "fit_spread", "fit_grad", "f_s0", "f_s1"]


def spec(var: str) -> dict:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    return VARS[var]


def reg_spec(var: str) -> dict:
    return spec(var)


def _over_a(D: dict) -> None:
    if not ("FR" in D and "lnT" in D):
        raise SystemExit("кадр не построен `wu_walk.over_a` (нет FR, lnT) — опора не W1-A, отказ")


def frame_for(D: dict, var: str) -> dict:
    """Кадр для `ws_walk.walk`: main — как есть; shift — ключи Z["main"], masks["main"] указывают на Z["shift"], masks["shift"] (сдвиг −252 сессии склада, `wk_walk.build`). Исходный кадр не меняется."""
    if spec(var)["z"] == "main":
        return D
    return dict(D, Z=dict(D["Z"], main=D["Z"]["shift"]), masks=dict(D["masks"], main=D["masks"]["shift"]))


def walk(D: dict, var: str, pool=None) -> list:
    """[(a, b, res)] по месяцам = `ws_walk.walk(frame_for(D, var), "ws1c", pool)` (сторож t⁺ > D — внутри). D — кадр над F_A (`wu_walk.over_a`)."""
    _over_a(D)
    return SW.walk(frame_for(D, var), PROC, pool)


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    """Сборка `ws_walk.assemble` (= `wk_walk.assemble`: F = F_A·exp(ln A) на обученных строках, иначе F_A копией); колонки F_A — опора, EXTRA — сведения оптимизации месяца."""
    df = SW.assemble(frame_for(D, var), PROC, parts)
    n = len(df)
    df["F_A"] = D["F0"][:n]
    cols = {c: np.full(n, np.nan) for c in EXTRA}
    for a, b, r in parts:
        if not r["active"]:
            continue
        info = r["fit"]
        cols["fit_start"][a:b], cols["fit_spread"][a:b], cols["fit_grad"][a:b] = info["start"], info["spread"], info["grad"]
        cols["f_s0"][a:b], cols["f_s1"][a:b] = info["f"][0], info["f"][1]
    for c in EXTRA:
        df[c] = cols[c]
    return df


def syn_frame() -> dict:
    """Кадр над F_A без реальной RV: rck — только колонки d, t_plus, F; поле rv для проверки `wk_walk.build` (> 0) — заглушка F S-RCK, затем NaN; F_A, S-RCK — `wu_walk.load_base` (sha, даты)."""
    if WFD.sha_file(WFD.RCK) != WFD.RCK_SHA:
        raise SystemExit("sha256 rck.parquet ≠ зафиксированному — отказ")
    x = pd.read_parquet(WFD.RCK, columns=RCK_COLS)
    if WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT):
        raise SystemExit("sha256 списка t⁺ или пар (d, t⁺) ≠ пакету — отказ")
    x["rv"] = x["F"].to_numpy(float)
    D = WK.build(x, WKD.load(WKD.OUT))
    D["x"] = D["x"].assign(rv=np.nan)
    D = UW.over_a(D, *UW.load_base(D))
    return KS.with_rv(D, np.full(len(D["F0"]), np.nan))


def run(var: str) -> pd.DataFrame:
    REG.require("Z", reg_spec(var)["id"])       # сторож «реестр до прогона» — до любого чтения данных; неизвестный вариант — отказ в spec
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    D = UW.load()
    parts = walk(D, var)
    bad = SW._prop_bad(frame_for(D, var), parts)
    if bad:
        raise SystemExit("свойство уровня нарушено: %s — запись отказана" % "; ".join(bad[:5]))
    df = assemble(D, var, parts)
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")):
        raise SystemExit("d, t_plus, rv ≠ rck побитно или не 2198 дат — запись отказана")
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("прогноз не конечен или ≤ 0 — запись отказана")
    (OUT / "_part").mkdir(parents=True, exist_ok=True)      # временный файл — в подкаталоге (оценщик читает только верхний уровень)
    tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    print("%s: записан %s; активных месяцев %d, строк маски %d, строк с обрезкой формы %d; выбран старт 0 (Q1) / 1 (нуль): %d / %d месяцев"
          % (VARS[var]["id"], f.name, int(df.groupby("refit")["active"].first().sum()), int(df["masked"].sum()), int(df.groupby("refit")["nclip"].first().sum()),
             int((df.groupby("refit")["fit_start"].first() == 0).sum()), int((df.groupby("refit")["fit_start"].first() == 1).sum())))
    return df


def check() -> list:
    """Только чтение. Ряды записаны — свойство на реальном пути и сверка с повторным walk побитно; не записаны — свойство уровня и равенство обёртки вызову `ws_walk.walk(·, "ws1c")`
    на синтетике над F_A (seeds разработки PRE_NULL, PRE_RED), реальная RV не используется."""
    bad = []
    saved = {v: OUT / (VARS[v]["id"] + ".parquet") for v in VARS}
    if not all(f.exists() for f in saved.values()):
        D = syn_frame()
        print("check: ряды W11-Z не записаны (до регистрации) — проверка на синтетике над F_A, seeds %d, %d; реальная RV не читается" % (PRE_NULL, PRE_RED))
        for name, Ds in (("нуль %d" % PRE_NULL, KS.with_rv(D, KS.null(D, PRE_NULL))), ("перераспределение %d" % PRE_RED, KS.with_rv(D, SS.redist(D, PRE_RED)))):
            for v in VARS:
                parts = walk(Ds, v)
                b = SW._prop_bad(frame_for(Ds, v), parts)
                ref = SW.walk(frame_for(Ds, v), PROC)
                same = all((r["p"].tobytes() == q["p"].tobytes() and r["lnA"].tobytes() == q["lnA"].tobytes()) if q["active"] else not r["active"] for (_, _, r), (_, _, q) in zip(parts, ref))
                bad += ["[%s] %s %s" % (name, v, x) for x in b] + ([] if same else ["[%s] %s: обёртка ≠ ws_walk.walk(ws1c) побитно" % (name, v)])
                print("check [%s] %s; обёртка = ws_walk.walk(ws1c) побитно: %s" % (name, SW._summary(VARS[v]["id"], SW.levels(Ds, parts)), same))
        return bad
    D = UW.load()
    for v, f in saved.items():
        parts = walk(D, v)
        bad += ["%s %s" % (v, b) for b in SW._prop_bad(frame_for(D, v), parts)]
        print("check " + SW._summary(VARS[v]["id"], SW.levels(D, parts)))
        again, old = assemble(D, v, parts), pd.read_parquet(f)
        same = list(old.columns) == list(again.columns) and all(old[c].to_numpy().tobytes() == again[c].to_numpy().tobytes() for c in again.columns)
        bad += [] if same else ["%s: записанный ряд ≠ повторный walk побитно" % VARS[v]["id"]]
        print("check: %s записанный = повторный walk побитно: %s" % (VARS[v]["id"], same))
    return bad


def main(argv) -> int:
    if "--run" in argv:
        i = argv.index("--run") + 1
        run(argv[i] if i < len(argv) else "")
        return 0
    if "--check" in argv:
        bad = check()
        print("OK" if not bad else "ОТКАЗ: " + "; ".join(bad[:20]))
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
