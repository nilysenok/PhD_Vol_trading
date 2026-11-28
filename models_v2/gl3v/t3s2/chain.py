"""Р5-SIMPLGB: цепочка кандидатов (карточка §3). Внутри измерения — до первого не прошедшего (50); отказ останавливает только своё измерение;
следующее измерение стартует от накопленного состояния принятых изменений. Решения (42) пишутся в `S2_DECISIONS.json` по одному разу;
база каждого кандидата — наиболее точная версия (59): минимум М17 dev среди `US.L4` + КЛ1 и ранее решённых кандидатов этого листа."""
from __future__ import annotations

import json
import os
from datetime import datetime

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t3s2 import sel, spec as S


def load() -> list:
    return json.loads(S.DECISIONS.read_text())["decisions"] if S.DECISIONS.exists() else []


def _save(rows: list) -> None:
    tmp = S.DECISIONS.with_suffix(".tmp")
    tmp.write_text(json.dumps({"decisions": rows}, indent=1, sort_keys=True, ensure_ascii=False, default=float))
    os.replace(tmp, S.DECISIONS)


def status() -> list:
    """Строки цепочки по порядку: id, измерение, значение, состояние кандидата (накопленное + своё), решение | причина, почему нет решения."""
    dec = {r["id"]: r for r in load()}
    state, stopped, out, wait = S.state_dict(), set(), [], False
    for k, dim, val in S.CHAIN:
        row = {"id": k, "dim": dim, "value": val, "state": {**state, **({} if dim == "cal" else {dim: val})}}
        if wait:
            row["status"] = "ждёт решения предыдущего"
        elif dim in stopped:
            row["status"] = "после остановки измерения не считался"
        elif k in dec:
            row |= {"status": "принята" if dec[k]["accepted"] else "не принята", "decision": dec[k]}
            if dec[k]["accepted"] and dim != "cal":
                state = {**state, dim: val}
            elif not dec[k]["accepted"]:
                stopped.add(dim)
        else:
            row["status"] = "не считался"
            wait = True
        out.append(row)
    return out


def next_candidate() -> dict | None:
    """Первый кандидат без решения, если все предыдущие решены; иначе None (цепочка закончена)."""
    for r in status():
        if r["status"] == "не считался":
            return r
    return None


def accepted_state() -> dict:
    """Накопленное состояние принятых изменений (= состояние последнего принятого кандидата; без принятых — L4)."""
    ok = [r for r in status() if r["status"] == "принята" and r["dim"] != "cal"]
    return ok[-1]["state"] if ok else S.state_dict()


def simplest_id() -> str:
    """Простейшая прошедшая версия: последний принятый кандидат с рядом, иначе база."""
    ok = [r["id"] for r in status() if r["status"] == "принята" and r["dim"] != "cal"]
    return ok[-1] if ok else S.BASE_ID


def base_for(k: str) -> tuple:
    """(id, КЛ, кадры) наиболее точной версии среди US.L4 + КЛ1 и решённых до k кандидатов с собственным рядом (59)."""
    best = (sel.m17_pair(S.BASE_ID, S.BASE_KL, "dev")["M17"], S.BASE_ID, S.BASE_KL)
    for r in load():
        if r["id"] == k:
            break
        if r["dim"] != "cal" and r["dev"]["M17"] < best[0]:
            best = (r["dev"]["M17"], r["id"], r["pick"])
    return best[1], best[2], dev_part(sel.final_frames(best[1], best[2]))


def dev_part(frames: list) -> list:
    """Шаги 2017–2021 (ряд базы `Us.L4` содержит и 2022–2025; решение (42) — только dev, ключи совпадают с рядом кандидата)."""
    return [d[d["date"].dt.year <= S.DEV_YEARS[-1]] for d in frames]


def decide(k: str) -> dict:
    """Решение (42) для кандидата k; запись один раз. KL0 — ряд L4 без калибровки; прочие — ряд кандидата с КЛ, выбранной на нём."""
    row = next((r for r in status() if r["id"] == k), None)
    if row is None or row["status"] != "не считался":
        raise SystemExit(f"{k}: решение недопустимо (статус: {row['status'] if row else 'нет такого'}) — ничего не записано")
    have = {r["id"] for r in reestr.read() if r["kind"] == "reg" and r["h"] == str(S.H)}
    miss = [i for i, *_ in S.pairs_of(k, row["state"], "dev") if i not in have]
    if miss or not S.series_id(k) in have and k != "KL0":
        raise SystemExit(f"{k}: не зарегистрировано до решения: {miss} — ничего не записано")
    bid, bkl, bf = base_for(k)
    own = S.BASE_ID if k == "KL0" else k
    cal_rows, pick = ([], "KL0") if k == "KL0" else sel.rows_dev(k)
    cand = dev_part(sel.final_frames(own, pick))
    r = sel.ni(cand, bf)
    d = {"id": k, "dim": row["dim"], "state": row["state"], "base_id": bid, "base_kl": bkl, "pick": pick, "cal_rows": cal_rows, "ni": r, "robust": sel.robust(cand, bf),
         "dev": sel.m17_pair(own, pick, "dev"), "accepted": bool(r["accepted"]), "series_sha": S.sha_files(S.paths(own, "dev")), "time": datetime.now().isoformat(timespec="seconds")}
    _save(load() + [d])
    return d
