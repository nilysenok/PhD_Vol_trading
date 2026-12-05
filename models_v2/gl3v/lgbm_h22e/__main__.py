"""CLI листа В22-CHLEN (проход 1, обучений нет). Из корня копии:

python3 -W ignore -m models_v2.gl3v.lgbm_h22e --data-root R (--base | --table | --check)
python3 -W ignore -m models_v2.gl3v.lgbm_h22e --check-cards

--base — известные ответы (ENS.K 0,434424; BAG 0,459742; BAG b = 1…8 0,459145; «только MON» 0,426707) и покрытие кадра рядами кандидатов; --table — запись таблиц и dev-рядов версий;
--check — сверка с записанным, проверки (сдвиг контроля, PIT слоёв, даты), ничего не пишет. Неизвестный аргумент, --gate, --full и несколько режимов — отказ (rc 2) без записи.
"""
from __future__ import annotations

import hashlib
import re
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

MODES = ("--base", "--table", "--check", "--check-cards")


def parse(a: list) -> tuple:
    """(режим, data-root) или (None, сообщение)."""
    bad = [x for x in a if x in ("--gate", "--full")]
    if bad:
        return None, f"отказ: {bad[0]} в этом листе не запускается (только dev)"
    mode, root, i = [], None, 0
    while i < len(a):
        if a[i] in MODES:
            mode.append(a[i])
        elif a[i] == "--data-root" and i + 1 < len(a):
            root, i = a[i + 1], i + 1
        else:
            return None, f"отказ: неизвестный аргумент {a[i]!r}"
        i += 1
    if len(mode) != 1 or (root is None and mode[0] != "--check-cards"):
        return None, "использование: --data-root R (--base | --table | --check); --check-cards"
    return mode[0], root


def cards_bad() -> list:
    """Расхождения (пусто — OK): sha карточек и PORYADOK = REGISTR.md; регистрация раньше mtime любого файла данных и таблиц листа."""
    from models_v2.gl3v.lgbm_h22e import outputs as O
    reg = (O.DOC / "REGISTR.md").read_text()
    bad = []
    for fid, rel, sha in re.findall(r"^\| (\S+) \| `([^`]+)` \| ([0-9a-f]{64}) \|", reg, re.M):
        p = O.MS.store.REPO / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            bad.append(f"{fid}: sha не совпал")
    m = re.search(r"REGISTERED_AT: (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) MSK", reg)
    if not m:
        return bad + ["нет REGISTERED_AT"]
    t0 = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=3))).timestamp()
    files = (list(O.OUT.glob("*")) if O.OUT.exists() else []) + [O.DOC / f for f in O.FILES if (O.DOC / f).exists()]
    return bad + [f"{p.name}: старше регистрации" for p in sorted(files) if p.stat().st_mtime < t0]


def base(R: dict) -> int:
    from models_v2.gl3v.lgbm_h22bag import score as SC
    from models_v2.gl3v.lgbm_h22e import score as MS
    from models_v2.gl3v.lgbm_h22n import ens
    D, S = R["D"], R["S"]
    got = {"ENS.K": ens.own_m17(D, S["ENS.ALL"]), "BAG": ens.own_m17(D, S["BAG.ALL"]), "BAG.b1-8": ens.own_m17(D, S["BAG8.ALL"]), "MON.only": ens.own_m17(D, S["BAGM.ALL"])}
    ok = True
    for k, v in MS.KNOWN.items():
        good = abs(got[k] - v) < MS.TOL
        ok = ok and good
        print(f"base: {k}: {got[k]:.6f} (ожидается {v}) {'OK' if good else 'НЕ СОШЛОСЬ'}")
    b = SC.base_line(R["w"])
    print(f"base: слои этого листа к конвейеру ENS.K: max |Δ ln F| ENS {b['dlnf_ens']}, K1 {b['dlnf_k1']}")
    ok = ok and b["dlnf_ens"] == 0.0 and b["dlnf_k1"] == 0.0
    for _, r in R["cov"].iterrows():
        print(f"cover: {r['кандидат']} {r['ряд']} s{r['зерно']}: строк ряда {r['строк_ряда']} / кадра {r['строк_кадра']}; кадр без ряда {r['кадр_без_ряда']}, ряд вне кадра {r['ряд_вне_кадра']}, дубли {r['дубли_ключей']}, "
              f"нечисловых {r['нечисловой_прогноз']}, max дата {r['max_дата_ряда']}, расхождение RV {r['расхождение_rv']:.1e}")
    print("base: OK" if ok else "base: НЕ СОШЛОСЬ — стоп")
    return 0 if ok else 1


def checks(R: dict) -> bool:
    """Сдвиг контроля (то же распределение, ряд изменён), PIT слоёв на BAG3 (изменение будущего не меняет прошлое), даты и имена прочитанных файлов."""
    from models_v2.gl3v.lgbm_h22e import define as DE
    from models_v2.gl3v.lgbm_h22n import ens
    D, S, e, rd = R["D"], R["S"], R["e"], R["rd"]
    x = R["x"]["H22-93"]
    xc = DE.shift_cyclic(x, D["ticker"].to_numpy(), D["date"].to_numpy())
    dist = float(np.abs(np.sort(x) - np.sort(xc)).max())
    changed = not np.array_equal(x, xc)
    print(f"shift: max |sort(x) − sort(x_252)| = {dist}; ряд изменён: {changed}")
    pre, past = R["pre"]["H22-93"], (D["date"] < "2020-01-01").to_numpy()
    lm = np.log(ens.layered(e, np.where(~past, pre * 1.5, pre)))
    dp, dq = (float(np.abs(lm[sel] - np.log(S["BAG3.T.ALL"])[sel]).max()) for sel in (past, ~past))
    print(f"pit: max |Δ ln F| на строках до 2020 при изменении ряда с 2020 года = {dp} (должно быть 0); на строках с 2020 года = {dq:.4f} (должно быть > 0)")
    L = rd.log
    names = sorted({v["file"] for v in L})
    mx = (max(v["max_tp_fit"] for v in L), max(v["max_date_test"] for v in L), D["tp"].max().date(), D["date"].max().date(), R["cov"]["max_дата_ряда"].max())
    badn = [n for n in names if any(w in n for w in DE.FORBIDDEN)]
    print(f"bounds: max t⁺ обучения {mx[0]}, max дата теста (мета) {mx[1]}, max t⁺ кадра {mx[2]}, max дата кадра {mx[3]}, max дата рядов кандидатов {mx[4]}; прочитано файлов BAG {len(names)}, запрещённых имён {len(badn)}")
    return dist == 0.0 and changed and dp == 0.0 and dq > 0.0 and max(str(v) for v in mx) <= "2021-12-31" and not badn and len(names) == 480


def main(a: list) -> int:
    mode, root = parse(a)
    if mode is None:
        print(root)
        return 2
    if mode == "--check-cards":
        bad = cards_bad()
        print("cards: OK" if not bad else f"cards: РАСХОЖДЕНИЕ {bad}")
        return 1 if bad else 0
    from models_v2.gl3v.lgbm_h22e import outputs as O, score as MS
    R = MS.build(root)
    if mode == "--base":
        return base(R)
    T, (V_, _) = O.texts(R, root), O.verdict(R)
    print(O.show(O.sheet(R)), O.show(V_), sep="\n")
    if mode == "--table":
        O.OUT.mkdir(parents=True, exist_ok=True)
        for n, t in T.items():
            (O.DOC / n).write_text(t)
        D = R["D"]
        for tag in MS.TAG.values():
            D[["date", "ticker", "rv"]].assign(f=R["S"][f"BAG3.{tag}.ALL"]).to_parquet(O.OUT / f"BAG3.{tag}.h22.dev.parquet", index=False)
        print("write:", *T)
        return 0
    ok = checks(R)
    bad = [n for n, t in T.items() if not (O.DOC / n).exists() or (O.DOC / n).read_text() != t]
    print("check: OK" if ok and not bad else f"check: РАСХОЖДЕНИЕ {bad}{'' if ok else ' (проверки сдвига / PIT / дат)'}")
    return 0 if ok and not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
