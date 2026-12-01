"""Заморозка горизонта (Р3-FXT, толкование (28)): `--plan h` | `--freeze h REV` | `--check h`.

Вход — `FIX_READY.md` команд T1, T2, T3 (`docs/otchety/gl3v/T*/FIX/`), `KAL/KAL_OSN.csv`, все `VERIFY*.md`. Манифест `docs/otchety/gl3v/FIX/FIX_h<h>.json`:
коммит, по каждой версии (точная, простая, прочие строки таблицы) id ряда, вариант КЛ, sha кода замыкания (как `m7z/frz.py`), sha файлов рядов,
М17 и D1 dev/full, ссылки на независимые проверки. Манифест пишет только `--freeze` (дирижёр), не перезаписывается.
Числа без строки в KAL (КЛ0) — из FIX_READY, источник в манифесте (`numbers_source`), сверка с пересчётом из рядов (`fix_h_num`).
Отказ: нет таблицы или рекомендованной версии у команды; у рекомендованной нет рядов, чисел или проверки «воспроизведено» / «с замечаниями».
`--check` ничего не пишет; красный — расхождение sha рядов или чисел, правка кода и проверок — предупреждение. Переиздание Р4-FIX — `fix_h_r4`.
Выпуск R13 (Р12-R13, (136), Ж-326): простая LightGBM h22 — `UPR10.LG22.T400` (`fix_h_s13`); у точных версий XGBoost и LightGBM — блок `hp` из файлов-источников (`fix_h_hp`); тест 2019 — в цепочке выпуска.
Выпуск R12 (Р9-R12, (134)): простые версии самостоятельных моделей — упрощения UPR8 (`fix_h_s12`), простая версия гибрида — по правилу выбора из абляции T4/ABL (`fix_h_abl`, блок `hybrid.simple` у всех h)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from ..m7z import frz
from . import fix_h_num as N
from . import fix_h_r4 as R4
from . import fix_h_hp as HP
from . import fix_h_hyb as HB
from . import fix_h_src as S
from . import fix_h_ver as V

VERSION = "fix-h-1"
OUT = S.DOCS / "FIX"
NUMS = ("m17_dev_raw", "m17_full_raw", "d1_dev_raw", "d1_full_raw", "m17_dev", "m17_full", "d1_dev", "d1_full")


def _fl(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if v != v else v


def numbers(v: dict, kr: dict | None) -> dict:
    """Числа версии: из KAL_OSN (если выбранный там вариант совпал с версией); без строки KAL и с КЛ0 — все четыре из FIX_READY; иначе только М17 full."""
    if (rd := N.from_ready(v, kr)) is not None:
        return rd
    if kr is not None and kr["selected"] == v["kl"]:
        return {"m17_dev_raw": _fl(kr["M17_dev_KL0"]), "m17_full_raw": _fl(kr["M17_full_KL0"]), "d1_dev_raw": _fl(kr["D1_dev_KL0"]), "d1_full_raw": _fl(kr["D1_full_KL0"]),
                "m17_dev": _fl(kr["M17_dev"]), "m17_full": _fl(kr["M17_full"]), "d1_dev": _fl(kr["D1_dev"]), "d1_full": _fl(kr["D1_full"])}
    return dict.fromkeys(NUMS) | {"m17_full_raw": v["m17_full_raw"], "m17_full": v["m17_full_cal"] if v["kl"] != "KL0" else v["m17_full_raw"]}


def _series(v: dict, kr, problems: list) -> dict:
    files = S.raw_files(v["series_id"], v["h"])
    if not files:
        problems.append(f"нет файлов исходного ряда {v['series_id']} h{v['h']}")
    if v["kl"] != "KL0":
        own = S.raw_files(f"{v['series_id']}.{v['kl']}", v["h"]) if kr is None else []  # калиброванный ряд самой команды (`T2H.Kv.KL2`)
        files = files + own
        if kr is None and not own:
            problems.append(f"в KAL_OSN нет ряда {v['series_id']} h{v['h']}: калиброванных рядов и чисел dev / D1 нет")
        elif kr is None:
            problems.append(f"в KAL_OSN нет ряда {v['series_id']} h{v['h']}: числа dev / D1 не из KAL_OSN")
        else:
            cf = S.kal_files(kr["model"], v["kl"], v["h"])
            problems += [f"нет файла {p.name}" for p in cf if not p.exists()]
            files = files + [p for p in cf if p.exists()]
    return {frz.rel(p): frz.sha_of(p) for p in files}


def _verify(v: dict, rows: list, problems: list) -> dict:
    sid, h, kl = v["series_id"], v["h"], v["kl"]; raw, cal = V.status(rows, sid, h, kl, False), (V.status(rows, sid, h, kl, True) if kl != "KL0" else None)
    req = cal if kl != "KL0" else raw  # у калиброванной версии нужна проверка именно с КЛ
    if not V.accepted(req):
        problems.append(f"нет независимой проверки «воспроизведено» / «с замечаниями» для {sid} h{h}" + (f" + {kl}" if kl != "KL0" else "")
                        + (f" (найден вердикт: {req['status']})" if req else ""))
    return {"raw": raw, "kl": cal, "required": req}


def build_version(team: str, h: int, row: dict, kal: dict, rows: list) -> dict:
    v = {"team": team, "model": S.TEAMS[team][0], "h": h, **row, "recommended": False}
    kr = kal.get((S.KAL_KEY.get(v["series_id"], S.ALIAS.get(v["series_id"], v["series_id"])), h))
    v["numbers"], v["numbers_source"] = numbers(v, kr), N.source(v, kr)
    pr = [f"КЛ в KAL_OSN ({kr['selected']}) не равна КЛ версии ({v['kl']})"] if kr is not None and kr["selected"] != v["kl"] else []
    pr += N.mismatches(v) if v["numbers_source"] == N.SRC_READY else []
    v["series"] = _series(v, kr, pr)
    v["verify"] = _verify(v, rows, pr)
    if any(v["numbers"][k] is None for k in ("m17_dev", "m17_full", "d1_dev", "d1_full")):
        pr.append("нет М17 или D1 dev / full")
    v["problems"] = pr
    return v


def team_plan(team: str, h: int, kal: dict, rows: list) -> dict:
    p = S.DOCS / team / "FIX/FIX_READY.md"
    if not p.exists():
        return {"versions": [], "blockers": [f"{team}: нет {p.relative_to(S.ROOT)}"]}
    sec = S.parse_ready(p.read_text(encoding="utf-8")).get(h)
    if not sec or not sec["rows"]:
        return {"versions": [], "blockers": [f"{team}: в FIX_READY нет таблицы версий для h = {h}"]}
    vs = [build_version(team, h, r, kal, rows) for r in sec["rows"]]
    tgt, rkl = S.rec_target(sec["rec"], sec["rows"])
    if tgt is None:
        return {"versions": vs, "blockers": [f"{team}: в FIX_READY нет рекомендованной версии для h = {h}"]}
    rec = next(v for v in vs if (v["role"], v["series_id"]) == (tgt["role"], tgt["series_id"]))
    rec["recommended"] = True
    bl = [f"{team}: рекомендованная {rec['series_id']} + {rec['kl']}: {x}" for x in rec["problems"]]
    if rkl and rkl != rec["kl"]:
        bl.append(f"{team}: КЛ в тексте рекомендации ({rkl}) не равна КЛ таблицы ({rec['kl']})")
    return {"versions": vs, "blockers": bl}


def plan(h: int, kal: dict | None = None, rows: list | None = None) -> dict:
    kal = S.read_kal() if kal is None else kal
    rows = V.read_rows() if rows is None else rows
    pl = R4.apply(h, {"h": h, "teams": {t: team_plan(t, h, kal, rows) for t in S.TEAMS}})  # переиздание Р4-FIX: роли и новые версии из FIX_R4_SPEC.csv
    HP.attach(pl)  # R13 (Ж-326): гиперпараметры точных версий XGBoost и LightGBM — из файлов-источников, не литералами
    pl["hybrid"] = HB.block(h)  # Р7-FIX8: канал гибрида C8 (HH½ h1, P5½ h5, M22 h22), (114), (118); выпуск R7 (h5 = C7 ANC) заменён
    return pl


def blockers(pl: dict) -> list:
    return [b for t in pl["teams"].values() for b in t["blockers"]] + [f"гибрид: {x}" for x in (pl.get("hybrid") or {}).get("problems", [])]


def print_plan(pl: dict) -> None:
    print(f"== План заморозки h = {pl['h']} ==")
    for t, tp in pl["teams"].items():
        print(f"-- {t} ({S.TEAMS[t][0]})")
        for v in tp["versions"]:
            st = (v["verify"]["required"] or {}).get("status", "нет")
            star = "РЕКОМЕНДОВАННАЯ " if v["recommended"] else ""
            print(f"  {star}{v['role']}: {v['series_id']} + {v['kl']}; рядов {len(v['series'])}; проверка: {st}; М17 full {v['numbers']['m17_full']}")
            for r in (v["verify"]["required"] or {}).get("refs", []):
                print("     ссылка:", r)
            for x in v["problems"]:
                print("     не хватает:", x)
        for b in tp["blockers"] if not tp["versions"] else []:
            print("  НЕТ:", b)
    for ln in HP.lines(pl):
        print(ln)
    if pl.get("hybrid"):
        hb = pl["hybrid"]
        print(f"-- канал гибрида {hb['id']} ({hb.get('stage', '—')}, {hb.get('kl', '—')}); М17 full {(hb.get('numbers') or {}).get('m17_full')}; рядов {len(hb.get('series', {}))}; проверка: {(hb.get('verify') or {}).get('status', 'нет')}")
        for r in (hb.get("verify") or {}).get("refs", []):
            print("     ссылка:", r)
        if hb.get("simple"):
            sb = hb["simple"]
            print(f"-- простая версия гибрида {sb['id']} ({sb.get('stage', '—')}, {sb.get('kl', '—')}); М17 full {(sb.get('numbers') or {}).get('m17_full')}; рядов {len(sb.get('series', {}))}; проверка: {(sb.get('verify') or {}).get('status', 'нет')}")
            for r in (sb.get("verify") or {}).get("refs", []):
                print("     ссылка:", r)
            if sb.get("selection"):
                sl = sb["selection"]
                print(f"     выбор (134): {sl['chosen']} — атомов {sl['atoms'][0]} → {sl['atoms'][1]}, потеря dev {sl['loss_dev_pct']:+.3f} %, ворота (131) да"
                      + ("" if sl["matches_expected"] else f"; НЕ совпадает с ожиданием (134): {sl['expected_134']}")
                      + "; ранжирование: " + ", ".join(f"{x['id']} (−{x['atoms_cut']} атомов, {x['loss_dev_pct']:+.3f} %)" for x in sl["ranked"]))
    bl = blockers(pl)
    print("Готово к заморозке: " + ("да" if not bl else "НЕТ"))
    for b in bl:
        print("  препятствие:", b)


def _code(pl: dict) -> tuple:
    groups, shas = {}, {}
    for tp in pl["teams"].values():
        for v in tp["versions"]:
            g = v["team"] + ("+kal" if v["kl"] != "KL0" else "")
            if g not in groups:
                groups[g] = {frz.rel(f): frz.sha_of(f) for f in S.code_files(v["team"], v["kl"] != "KL0")}
                shas[g] = hashlib.sha256("".join(k + x for k, x in sorted(groups[g].items())).encode()).hexdigest()
            v["code_group"], v["code_sha"] = g, shas[g]
    return groups, shas


def freeze(h: int, rev: str, out: Path = OUT) -> int:
    path = Path(out) / f"FIX_h{h}.json"
    if path.exists():
        print(f"ОТКАЗ: {path.name} уже есть, манифест не перезаписывается")
        return 2
    pl = plan(h)
    if blockers(pl):
        print_plan(pl)
        print("ОТКАЗ: заморозка не записана")
        return 2
    groups, _ = _code(pl)
    Path(out).mkdir(parents=True, exist_ok=True)
    doc = {"v": VERSION, "h": h, "release": R4.RELEASE, "commit": frz.resolve_commit(rev), "code": groups, "versions": [v for t in pl["teams"].values() for v in t["versions"]]}
    if pl.get("hybrid"):
        doc["hybrid"] = pl["hybrid"]
    frz.write(path, doc)
    print(f"записано {path}")
    return 0


def check(h: int, out: Path = OUT) -> int:
    """Только чтение: красный — sha рядов или числа; предупреждение — код и проверки."""
    fz = frz.load(Path(out) / f"FIX_h{h}.json")
    if fz is None:
        return frz.report([f"манифеста FIX_h{h}.json нет"], [], "")
    red, warn, now = [], [], plan(h)
    cur = {(v["team"], v["role"], v["series_id"], v["kl"]): v for t in now["teams"].values() for v in t["versions"]}
    for v in fz["versions"]:
        k, tag = (v["team"], v["role"], v["series_id"], v["kl"]), f"{v['team']} {v['role']} {v['series_id']}+{v['kl']}"
        red += [f"{tag}: ряд {f} изменён или отсутствует" for f, s in v["series"].items() if not (S.ROOT / f).exists() or frz.sha_of(S.ROOT / f) != s]
        n = cur.get(k) or next((x for kk, x in cur.items() if (kk[0], kk[2], kk[3]) == (k[0], k[2], k[3])), None)  # R12: роль версии могла смениться в выпуске (прежняя простая); числа и ряды — по id и КЛ
        if n is None or any(_ne(n["numbers"][x], v["numbers"][x]) for x in NUMS):
            red.append(f"{tag}: числа в источниках не совпали с манифестом")
        red += [f"{tag}: {x}" for x in (n or {}).get("problems", []) if x.startswith(N.MISMATCH)]
        if n is not None and (n["verify"]["required"] or {}).get("status") != (v["verify"]["required"] or {}).get("status"):
            warn.append(f"{tag}: статус независимой проверки изменился")
    for g, files in fz["code"].items():
        ch = [f for f, s in files.items() if not (S.ROOT / f).exists() or frz.sha_of(S.ROOT / f) != s]
        if ch:
            warn.append(f"код {g} изменён после заморозки: {', '.join(ch[:5])}" + (" …" if len(ch) > 5 else ""))
    hr, hw = HB.check(fz, h)  # Р7-FIX8: блок `hybrid` (все h) — sha рядов и числа красные, код — предупреждение
    return frz.report(red + hr + HP.check(fz), warn + hw, f"заморозка h = {h}: ряды и числа совпали")


def check_cli(h: int, out: Path = OUT) -> int:
    """`--check`: ряд, который не читается (ArrowInvalid, OSError, …), — красное сообщение с именами изменённых рядов, а не трассировка (DEF7, п. 1)."""
    try:
        return check(h, out)
    except Exception as e:  # noqa: BLE001
        fz = frz.load(Path(out) / f"FIX_h{h}.json") or {}
        rows = [(f"{v['team']} {v['role']} {v['series_id']}+{v['kl']}", v["series"]) for v in fz.get("versions", [])]
        rows += [(f"гибрид {b['id']}", b["series"]) for b in [fz.get("hybrid")] if b]
        red = [f"{tag}: ряд {f} изменён или отсутствует" for tag, ser in rows for f, s in ser.items() if not (S.ROOT / f).exists() or frz.sha_of(S.ROOT / f) != s]
        return frz.report(red + [f"проверка не завершена: ряд не читается ({type(e).__name__}: {str(e)[:100]})"], [], "")


def _ne(a, b) -> bool:
    return (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-12)


def main(argv: list) -> int:
    run = {("--plan", 2): lambda: print_plan(plan(int(argv[1]))) or 0, ("--freeze", 3): lambda: freeze(int(argv[1]), argv[2]), ("--check", 2): lambda: check_cli(int(argv[1]))}
    if argv and (argv[0], len(argv)) in run:
        return run[(argv[0], len(argv))]()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
