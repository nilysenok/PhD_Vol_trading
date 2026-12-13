"""Р7-T8: тесты под выпуск FIX R8 (толкования (116), (119), (120), (121); состав — `docs/cikly/zh321_k1_n1.md`, разд. 4).

R8: HAR-J h1 `T1S5.h1.Z.K1E1` (простая и рекомендованная), XGBoost h1 `T2S3.S1` и h22 `T2S4.Kc` (точная и простая), LightGBM h5 `T3S3.h5.S1` (простая; точная остаётся `T3S2.R2`),
канал гибрида C8 на трёх горизонтах (HH½ h1, P5½ h5, M22 h22). R8 заморожен (коммит `6311809e`, Р7-T8b): метки `xfail(strict=True)` «до заморозки» сняты, тесты на живом манифесте обязаны проходить.
Выпуск R7 для синтетики и «прежнего выпуска» — архив `FIX/arhiv/FIX_h<h>_6311809e.json` (закреплён по sha), а не живой манифест (класс № 224 (г)). Статус новых версий — по реестру вердиктов
`VERIFY_STATUS_ITOG.csv`: ожидание считается своим чтением csv (`test_gl3v_fixt_lib.registry_latest`), код `fix_h_ver` для ожидания не вызывается. Ничего не пишется: боевые `REESTR.csv`, `FIX/` и `arhiv/` —
по sha до и после (классы № 222 (г), 226 (а)).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re

import pytest
import test_gl3v_fixt_lib as FL
import gl3v_fixt8_lib as L8

from models_v2.gl3v.common import fix_h_ver, reestr

R7_COMMIT = "6311809e"  # имя архива R7 = первые 8 знаков коммита манифеста R8 (правило `FL.prev`)
R7_SHA = {  # sha манифестов выпуска R7 (= blob HEAD на 30.11.2026): после заморозки R8 они лежат в `arhiv/FIX_h<h>_<commit R8>.json` побитно
    1: "b4d51f6e292672872aeeb84a08a426a1521c67d692787fcbafe80778fadd99ab",
    5: "deb9e7c99ad9707730f2e42f4eb9cee82322a00b991dc0dd132fc23ce23116a9",
    22: "06855801c97a09d193f33629014a717bee7d341700d480d306e3f19fc21cec69",
}
R7_SPEC_SHA = "54b7529ff109e3db33d9de922032260f4f3d694c0261ecd09447c1c027012431"
C8_SERIES = L8.C8_SERIES
LIVE = {h: FL.load(h) for h in FL.HS}  # действующий выпуск (после заморозки R9 — R9)
DOCS = {h: FL.chain(h, 8) for h in FL.HS}  # R8 — закрытый выпуск: проверяется по своему архиву (имя = коммит заменившего R9), не по живому манифесту (класс № 178)
R9 = {h: FL.chain(h, 9) for h in FL.HS}  # R9 — закрытый выпуск (с R10 — архив под именем коммита R10); тесты R9 идут по нему, не пропускаются
R9_SPEC = FL.FIX / "FIX_R4_SPEC.csv" if L8.release(1) == 9 else FL.spec_archive(FL.chain(1, 10))  # спецификация R9: живая, пока R9 действует; потом — архив под коммитом R10
R7 = {h: json.loads((FL.ARH / f"FIX_h{h}_{R7_COMMIT}.json").read_text(encoding="utf-8")) for h in FL.HS}  # выпуск R7 из архива (основа синтетического R8)
R6 = {h: json.loads((FL.ARH / f"FIX_h{h}_{R7[h]['commit'][:8]}.json").read_text(encoding="utf-8")) for h in FL.HS}  # прежний для R7 (архив по имени коммита R7)


def sha_tree() -> dict:
    out = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(FL.FIX.glob("*.json")) + sorted(FL.FIX.glob("*.csv")) + sorted(FL.ARH.glob("*"))}
    out["REESTR"] = hashlib.sha256(reestr.REESTR.read_bytes()).hexdigest()
    return out


@pytest.fixture(scope="module", autouse=True)
def _nothing_written():
    before = sha_tree()
    yield
    assert sha_tree() == before, "тест листа Р7-T8 изменил боевые FIX/ или REESTR.csv"


# ---- независимо от заморозки: ряды C8 ----
@pytest.mark.parametrize("h", FL.HS)
def test_c8_series_m17_equals_report(h):
    """Известный ответ: независимый М17 full ряда C8 (`y`, `lnf`) = число итога `C8_FULL.md`; резерв B0 — `B0 …` в итоге; канал ≠ резерв."""
    p = L8.ROOT / C8_SERIES[h]
    got, b0 = L8.m17(p, "full"), L8.m17(p, "full", "reserve")
    assert round(got, 4) == L8.report_m17(h) and got != b0
    text = (L8.OT / "T4/C8/C8_FULL.md").read_text(encoding="utf-8").split(f"## h = {h}\n")[1].split("## h")[0]
    assert f"B0 {b0:.4f}" in text


@pytest.mark.parametrize("h", FL.HS)
def test_c8_block_helper_known_answer_and_mutants(h, tmp_path):
    """`block_problems`: честный блок из ряда C8 чист; мутанты (число сдвинуто, канал = резерв, sha подменён, ряд другого горизонта, гибрид в versions, нет файла) ловятся."""
    b = L8.block_from_series(h, C8_SERIES[h], f"T4C8H{h}.F")
    assert L8.block_problems(h, b) == []
    shifted = json.loads(json.dumps(b))
    shifted["numbers"]["m17_full"] += 1e-4
    assert L8.block_problems(h, shifted)
    as_reserve = json.loads(json.dumps(b))
    as_reserve["numbers"]["m17_full"] = as_reserve["numbers"]["m17_full_b0"]  # канал указывает на резерв B0
    assert any("резерв" in x for x in L8.block_problems(h, as_reserve))
    bad_sha = json.loads(json.dumps(b))
    bad_sha["series"] = {f: "0" * 64 for f in b["series"]}
    assert L8.block_problems(h, bad_sha)
    other = next(x for x in FL.HS if x != h)
    swapped = json.loads(json.dumps(b))
    swapped["series"] = {C8_SERIES[other]: FL.sha(L8.ROOT / C8_SERIES[other])}  # ряд другого горизонта под блоком h
    assert L8.block_problems(h, swapped)
    assert L8.block_problems(h, dict(b, id=f"T4C8H{other}.F", registry=[f"T4C8H{other}.F"]))  # id называет другой горизонт
    assert L8.block_problems(h, b, versions=[{"role": "hybrid", "series_id": "x"}])
    assert L8.block_problems(h, b, root=tmp_path)  # файлов нет в корне
    assert L8.block_problems(h, None)


def test_live_blocks_are_clean_where_present():
    """На действующем выпуске (R7: h5; R8, R9: все три) блок hybrid чист; число по независимому пересчёту — не равно резерву."""
    for h, d in LIVE.items():
        if L8.hybrid(h, d):
            assert L8.block_problems(h, L8.hybrid(h, d), versions=d["versions"]) == [], h


def test_frame_schemas_r7_and_r8_agree_on_channel_and_reserve():
    """Схемы R7 (`f`, `f_B0`) и R8 (`lnf`, `lb0`/`lf0`) читаются одной функцией; на h5 R7 и C8 каналы — разные ряды (ANC ≠ P5½ по числу)."""
    r7 = L8.ROOT / "data/regen/gl3v/T4/T4C7H5.ANC.full_h5.parquet"
    f7, b7 = L8.frame(r7), L8.frame(r7, "reserve")
    assert list(f7.columns) == ["date", "ticker", "rv", "f", "tp"] and (f7["f"] != b7["f"]).any()
    f8 = L8.frame(L8.ROOT / C8_SERIES[5])
    assert (f8["rv"] > 0).all() and len(f8) == len(f7)
    assert abs(L8.m17(r7, "full") - L8.m17(L8.ROOT / C8_SERIES[5], "full")) > 1e-5


# ---- независимо от заморозки: роли R8-подобного манифеста (синтетика на живом) ----
def r8_like(d: dict, model: str, new_id: str, team: str) -> dict:
    """Синтетический R8: рекомендованная версия модели получает копию под новым id с теми же ролями; прежняя теряет роли и переходит в `extra:` (как делает выпуск)."""
    out = FL.mutate(d, lambda x: None)
    old = next(v for v in out["versions"] if v["model"] == model and v["recommended"] and not FL.is_control(v))
    new = json.loads(json.dumps(old))
    new.update(series_id=new_id, team=team)
    out["versions"].append(new)
    old["r4"]["roles"], old["recommended"], old["role"] = [], False, "extra:справочно: прежняя рекомендованная"
    return out


def test_r8_like_roles_known_answer_and_mutants():
    d = R7[1]  # основа — выпуск R7 из архива (в живом R8 рекомендованная HAR-J уже T1S5, прежняя T1S4 без ролей)
    p = R6[1]["versions"]
    ok = r8_like(d, "HAR-J", "T1S5.h1.Z.K1E1", "T1")
    assert FL.role_problems(ok["versions"], p) == [] and FL.moved_out_problems(d["versions"], ok["versions"]) == []
    assert L8.holders(ok["versions"], "HAR-J", "recommended") == ["T1S5.h1.Z.K1E1"]
    both = FL.mutate(ok, lambda x: next(v for v in x["versions"] if v["series_id"] == "T1S4.h1.R1")["r4"].update(roles=["simplest", "recommended"]))
    assert FL.role_problems(both["versions"], p), "роль у двух версий не поймана"  # прежняя не потеряла роль
    not_moved = FL.mutate(ok, lambda x: next(v for v in x["versions"] if v["series_id"] == "T1S4.h1.R1").update(role="simple"))
    assert FL.moved_out_problems(d["versions"], not_moved["versions"]), "роль снята, строка не помечена extra — не поймано"
    on_control = FL.mutate(ok, lambda x: next(v for v in x["versions"] if v["series_id"] == "T1S2.R1")["r4"].update(roles=["simplest"]))
    assert FL.role_problems(on_control["versions"], p), "роль на контроле HAR-RV не поймана"


def spec_of(docs: dict) -> list:
    """Спецификация, записанная по манифестам (известный ответ для `spec_problems`): живой `FIX_R4_SPEC.csv` обновляют до заморозки, поэтому на R7 он с манифестом не равен."""
    return [{"h": str(h), "team": v["team"], "model": v["model"], "role": v["role"], "series_id": v["series_id"], "kl": v["kl"], "rec": "да" if v["recommended"] else "нет",
             "source": "x", "decision": v["r4"]["decision"]} for h in FL.HS for v in docs[h]["versions"]]


def test_spec_vs_manifest_known_answer_and_mutants_on_live_release():
    """Строки спецификации против манифестов (роль, рекомендованность, решение); мутанты: рекомендованность строки, строка выброшена, роль строки, строка без версии. Ряды — по манифестам выпуска;
    живой `FIX_R4_SPEC.csv` с манифестом сверяет R9-тест ниже (спецификацию меняют раньше манифестов)."""
    rows = spec_of(LIVE)
    assert L8.spec_problems(rows, LIVE) == []
    flipped = [dict(r, rec="нет" if r["rec"] == "да" else "да") if i == 0 else r for i, r in enumerate(rows)]
    assert L8.spec_problems(flipped, LIVE)
    assert L8.spec_problems(rows[1:], LIVE)  # версия манифеста без строки
    other_role = [dict(r, role="exact" if r["role"] != "exact" else "simple") if i == 1 else r for i, r in enumerate(rows)]
    assert L8.spec_problems(other_role, LIVE)  # роль строки изменена
    assert L8.spec_problems(rows + [dict(rows[0], series_id="NOPE")], LIVE)  # строка без версии


def test_decision_problems_new_version_reproduced_needs_a_real_report(tmp_path):
    """Новая версия выпуска вправе быть «воспроизведено», только если ссылка называет существующий `VERIFY*.md` с её id; без файла или без id — красное."""
    d = R7[1]
    p = R6[1]["versions"]
    new = r8_like(d, "HAR-J", "T1S5.h1.Z.K1E1", "T1")
    v = next(x for x in new["versions"] if x["series_id"] == "T1S5.h1.Z.K1E1")
    v["verify"]["required"].update(status="воспроизведено", refs=["VERIFY_NEW8.md разд. 1 (воспроизведено)"])
    assert any("без отчёта проверки" in b for b in L8.decision_problems(new["versions"], p, root=tmp_path))  # файла нет
    (tmp_path / "VERIFY_NEW8.md").write_text("| `T1S5.h1.Z.K1E1` h1 | воспроизведено |\n", encoding="utf-8")
    assert L8.decision_problems(new["versions"], p, root=tmp_path) == []
    (tmp_path / "VERIFY_NEW8.md").write_text("| `T1S5.h1.OTHER` h1 | воспроизведено |\n", encoding="utf-8")  # файл есть, id другой
    assert any("без отчёта проверки" in b for b in L8.decision_problems(new["versions"], p, root=tmp_path))
    v["verify"]["required"].update(refs=["VERIFY_NEW8.md разд. 1"])  # ссылка без слова «воспроизведено»
    assert any("без ссылки на проверку" in b for b in L8.decision_problems(new["versions"], p, root=tmp_path))


def write_registry(root, rows: list) -> None:
    """Реестр вердиктов во временном каталоге (схема боевого: объект, вердикт, sha256, время, примечание)."""
    lines = ["объект,вердикт,sha256,время,примечание"] + [f'"{o}",{v},{"0" * 64},30.11 13:1x,x' for o, v in rows]
    (root / FL.REGISTRY).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_decision_problems_new_version_backed_by_registry_row_and_mutants(tmp_path):
    """Новая версия «воспроизведено» / «с замечаниями» держится на строке реестра вердиктов: объект в ссылке называет id версии, последняя строка объекта реестра — подтверждающий вердикт.
    Мутанты: в реестре нет объекта; объект чужого id; последняя строка «не воспроизведено» (реестр дополняется, последняя главнее); слово вне таблицы; ссылка без объекта."""
    p = R6[1]["versions"]
    new = r8_like(R7[1], "HAR-J", "T1S5.h1.Z.K1E1", "T1")
    v = next(x for x in new["versions"] if x["series_id"] == "T1S5.h1.Z.K1E1")
    ref = f"{FL.REGISTRY}: T1S5.h1.Z.K1E1 dev — воспроизведено (29.11.2026 12:01)"
    v["verify"]["required"].update(status="воспроизведено", refs=[ref])

    def bad(rows=None, refs=None, status=None):
        if rows is not None:
            write_registry(tmp_path, rows)
        v["verify"]["required"].update(refs=refs or [ref], status=status or "воспроизведено")
        return any("без отчёта проверки" in b for b in L8.decision_problems(new["versions"], p, root=tmp_path))

    assert not bad([("T1S5.h1.Z.K1E1 dev", "воспроизведено")])  # честная строка
    assert not bad([("T1S5.h1.Z.K1E1 dev", "воспроизведено с замечанием")], status="с замечаниями")  # «с замечаниями» — тоже требует проверки и находит её
    assert not bad([("T1S5.h1.Z.K1E1 dev", "подтверждена")])  # слово VERIFY_B6 — в реестре тоже подтверждает
    assert bad([("XGBoost h1 S1 (T2S3.S1)", "воспроизведено")]), "в реестре нет объекта ссылки — не поймано"
    assert bad([("T1S5.h1.OTHER dev", "воспроизведено")], refs=[f"{FL.REGISTRY}: T1S5.h1.OTHER dev — воспроизведено (x)"]), "объект чужого id — не поймано"
    assert bad([("T1S5.h1.Z.K1E1 dev", "воспроизведено"), ("T1S5.h1.Z.K1E1 dev", "не воспроизведено")]), "последняя строка «не воспроизведено» — не поймано"
    assert bad([("T1S5.h1.Z.K1E1 dev", "воспроизведено"), ("T1S5.h1.Z.K1E1 dev", "частично")]), "слово вне таблицы подтвердило версию"
    assert bad(refs=[f"{FL.REGISTRY}: без объекта"]), "ссылка без объекта — не поймано"
    assert bad([("T1S5.h1.Z.K1E1 dev", "не подтверждена")]), "«не подтверждена» засчитана"

def test_hybrid_block_status_backed_by_registry_rows_and_mutants(tmp_path):
    """Статус блока `hybrid` (каналы C8) держится на строках реестра: и ряд full, и dev-единица названы, последняя строка каждой — подтверждающая. Мутанты: нет строки единицы; последняя «не воспроизведено»; строки другого горизонта."""
    b = json.loads(json.dumps(DOCS[1]["hybrid"]))
    assert L8.backed_block(b)  # боевой реестр
    full, unit = "T4C8H1.F.full_h1 (HH½ full)", "T4C8H1.unit_h1_O (HH½ dev)"
    write_registry(tmp_path, [(full, "воспроизведено"), (unit, "воспроизведено")])
    assert L8.backed_block(b, tmp_path)
    write_registry(tmp_path, [(full, "воспроизведено")])
    assert not L8.backed_block(b, tmp_path), "нет строки dev-единицы — не поймано"
    write_registry(tmp_path, [(full, "воспроизведено"), (unit, "воспроизведено"), (unit, "не воспроизведено")])
    assert not L8.backed_block(b, tmp_path), "последняя строка «не воспроизведено» — не поймано"
    write_registry(tmp_path, [("T4C8H5.F.full_h5 (P5½ full)", "воспроизведено"), ("T4C8H5.unit_h5_O (P5½ dev)", "воспроизведено")])
    assert not L8.backed_block(b, tmp_path), "строки другого горизонта засчитаны"
    assert not L8.backed_block(dict(b, verify={"status": "воспроизведено", "refs": []}), tmp_path), "блок без ссылок проверки признан подкреплённым"


def test_verdict_mapping_checker_accepts_declared_mapping_and_rejects_mutants():
    """Объявленное отображение «подтверждена» → «воспроизведено», «подтверждена с оговорками» → «с замечаниями»; «не подтверждена» — не «воспроизведено».
    Отображение — `fix_h_ver.map_verdict` (читает реестр вердиктов); `verdict_of` читает только `VERIFY*.md` по прежним словам и отображения не имеет."""
    table = [("подтверждена", {"воспроизведено"}), ("**подтверждена**", {"воспроизведено"}), ("подтверждена с оговорками", {"с замечаниями"}),
             ("не подтверждена", {None, "не воспроизведено"}), ("воспроизведено", {"воспроизведено"}), ("не воспроизведено", {"не воспроизведено"}),
             ("допустимо с оговоркой", {None})]

    def accepts(fn) -> bool:
        return all(fn(c) in w for c, w in table)

    assert accepts(fix_h_ver.map_verdict)  # отображение R8 объявлено в коде
    assert not accepts(fix_h_ver.verdict_of)  # прежняя функция чтения `VERIFY*.md` отображения не имеет — проверяльщик её отвергает (слова R8 «подтверждена» она не знает)
    assert not accepts(lambda c: "воспроизведено")  # мутант «всё — воспроизведено»
    assert not accepts(lambda c: "воспроизведено" if "подтвержд" in c else None)  # мутант: «не» и «с оговорками» потеряны


# ---- синтетический R8 на живом R7: проверяльщики R8 исполняются сейчас (не только после заморозки) ----
def promote(d: dict, model: str, new_id: str, team: str, roles: list, keep_exact: bool = False) -> None:
    """Выпуск R8 в миниатюре: рекомендованная версия модели получает копию под новым id с ролями `roles`; прежняя — `extra:` без ролей (или остаётся точной, `keep_exact`)."""
    old = next(v for v in d["versions"] if v["model"] == model and v["recommended"] and not FL.is_control(v))
    new = json.loads(json.dumps(old))
    new.update(series_id=new_id, team=team, role="exact" if "exact" in roles else "simple", recommended="recommended" in roles)
    new["r4"]["roles"] = roles
    d["versions"].append(new)
    if keep_exact:
        old["r4"]["roles"], old["recommended"], old["role"] = ["exact"], False, "exact"
    else:
        old["r4"]["roles"], old["recommended"], old["role"] = [], False, "extra:справочно: прежняя рекомендованная"


def synthetic_r8() -> dict:
    docs = {h: json.loads(json.dumps(R7[h])) for h in FL.HS}  # основа — архив R7: версии R8 строятся на нём как выпуск; от живого R8 повторное «повышение» не имеет смысла
    for h, model, sid, roles in L8.R8_ROLES:
        if "exact" in roles and sid in {"T3S2.R2"}:
            continue
        keep = model == "LightGBM"
        promote(docs[h], model, sid, sid[:2], [r for r in ("exact", "simplest", "recommended") if r in roles], keep_exact=keep)
    for h in FL.HS:
        docs[h]["release"] = 8
        docs[h]["hybrid"] = L8.block_from_series(h, C8_SERIES[h], f"T4C8H{h}.F")
    return docs


def test_synthetic_r8_is_clean_for_role_and_hybrid_checkers():
    syn = synthetic_r8()
    prevs = {h: R7[h] for h in FL.HS}  # в синтетике «прежний выпуск» — R7 из архива
    assert L8.r8_role_problems(syn, prevs) == []
    for h in FL.HS:
        assert L8.r8_hybrid_problems(h, syn[h]) == [], h


def test_synthetic_r8_mutants_are_caught():
    syn, prevs = synthetic_r8(), {h: R7[h] for h in FL.HS}
    both = copy.deepcopy(syn)
    next(v for v in both[1]["versions"] if v["series_id"] == "T1S4.h1.R1")["r4"]["roles"] = ["simplest", "recommended"]
    assert L8.r8_role_problems(both, prevs), "прежняя рекомендованная сохранила роли — не поймано"
    missing = copy.deepcopy(syn)
    missing[22]["versions"] = [v for v in missing[22]["versions"] if v["series_id"] != "T2S4.Kc"]
    assert L8.r8_role_problems(missing, prevs), "нет T2S4.Kc — не поймано"
    only_exact = copy.deepcopy(syn)
    next(v for v in only_exact[5]["versions"] if v["series_id"] == "T3S3.h5.S1")["r4"]["roles"] = ["simplest"]
    assert L8.r8_role_problems(only_exact, prevs), "у T3S3 снята рекомендованность — не поймано"
    lost_exact = copy.deepcopy(syn)
    next(v for v in lost_exact[5]["versions"] if v["series_id"] == "T3S2.R2")["r4"]["roles"] = []
    assert L8.r8_role_problems(lost_exact, prevs), "T3S2.R2 потеряла роль точной — не поймано"
    for h in FL.HS:
        for fn, what in ((lambda b: b.update(id=f"T4C7H{h}.ANC", registry=[f"T4C7H{h}.ANC"]), "id канала R7"),
                         (lambda b: b["numbers"].update(m17_full=b["numbers"]["m17_full"] + 1e-3), "число сдвинуто"),
                         (lambda b: b.update(series={}), "нет рядов"),
                         (lambda b: b.pop("frame"), "нет описания канала frame"),
                         (lambda b: b["frame"].update(forecast=b["frame"]["base"]["col"]), "прогноз — столбец B0 (канал указывает на резерв)"),
                         (lambda b: b["frame"]["base"].update(col="f_nope"), "столбца B0 нет в файле"),
                         (lambda b: b["frame"].update(log=False), "ln F читается как F"),
                         (lambda b: b["frame"].update(ref={"col": "lb0", "label": "x"}), "справочный ряд там, где его нет по решению (47)" if h != 5 else "справочный ряд h5 подменён"),
                         (lambda b: b["series"].pop(next(p for p in b["series"] if p.endswith(".pkl"))), "нет dev-единицы"),
                         (lambda b: b.update(stage="ANC"), "ступень R7")):
            bad = json.loads(json.dumps(syn[h]))
            fn(bad["hybrid"])
            assert L8.r8_hybrid_problems(h, bad), (h, what)
        no_block = json.loads(json.dumps(syn[h]))
        del no_block["hybrid"]
        assert L8.r8_hybrid_problems(h, no_block), h
        still_7 = dict(syn[h], release=7)
        assert L8.r8_hybrid_problems(h, still_7), h


# ---- выпуск R8 по своему архиву (замороженный; класс № 178) ----
@pytest.mark.parametrize("h", FL.HS)
def test_r8_hybrid_block_on_three_horizons_from_manifest(h):
    """Канал гибрида C8 в манифесте R8 (архив) каждого горизонта: блок чист (sha, числа — независимый пересчёт из ряда), название — T4C8H<h>, число full = итог C8 (4 знака), ≠ резерву."""
    assert L8.r8_hybrid_problems(h, DOCS[h]) == []


def test_r8_roles_from_spec_and_manifest():
    """Роли R8: новые версии и сохранившиеся точные несут ровно свои роли; спецификация R8 (архив) = манифест R8; прежние держатели ролей — `extra:` без рекомендации."""
    assert L8.r8_role_problems(DOCS, R7) == []
    assert L8.spec_problems(L8.spec_rows(FL.spec_archive(FL.chain(1, 9))), DOCS) == []  # спецификация R8 — архив под именем коммита R9, а не действующего выпуска (класс № 178)
    assert L8.holders(DOCS[1]["versions"], "HAR-J", "recommended") == ["T1S5.h1.Z.K1E1"]
    assert not any(v["series_id"] == "T1S4.h1.R1" and v["r4"]["roles"] for v in DOCS[1]["versions"])  # прежняя рекомендованная — справочная


@pytest.mark.parametrize("h", FL.HS)
def test_r8_archive_of_r7_by_commit_name_is_bitwise(h):
    """Правило `FL.prev`: архив прежнего выпуска лежит под именем коммита заменившего манифеста; архив R7 лежит под именем коммита R8 и побитно равен R7 (sha = blob HEAD до R8),
    в R8 все его версии сохранены; архив R8 лежит под именем коммита действующего манифеста."""
    r8 = DOCS[h]
    arch = FL.ARH / f"FIX_h{h}_{r8['commit'][:8]}.json"
    assert arch.exists(), arch.name
    assert r8["commit"][:8] == R7_COMMIT and FL.sha(arch) == R7_SHA[h] and R7[h]["release"] == 7 and r8["release"] == 8
    assert (FL.ARH / f"FIX_h{h}_{LIVE[h]['commit'][:8]}.json").exists() and int(LIVE[h]["release"]) >= 8
    assert FL.reissue_problems(R7[h]["versions"], r8["versions"], strict=False) == []
    if h == 1:  # спецификация R7 — в архиве того же коммита
        assert FL.sha(FL.spec_archive(r8)) == R7_SPEC_SHA


def test_r8_new_versions_pending_or_backed_by_a_report():
    docs, prevs = DOCS, R7
    new = {sid for h in FL.HS for sid in (v["series_id"] for v in docs[h]["versions"] if FL.key(v) not in {FL.key(o) for o in prevs[h]["versions"]})}
    assert {"T1S5.h1.Z.K1E1", "T2S3.S1", "T2S4.Kc", "T3S3.h5.S1"} <= new
    for h in FL.HS:
        assert L8.decision_problems(docs[h]["versions"], prevs[h]["versions"]) == [], h


def test_r8_verdict_mapping_declared_in_code(tmp_path):
    """Вердикт проверки «подтверждена» читается как «воспроизведено» (объявлено в коде), «с оговорками» — «с замечаниями»; через публичные `read_registry` и `registry_status` (реестр вердиктов,
    последняя строка объекта главнее, слово вне таблицы статуса не даёт, id без строки — «ждёт проверки»; в R8 статус берётся из реестра, а не из прозы `VERIFY*.md`)."""
    write_registry(tmp_path, [("LightGBM h5 S1 (T3S3.h5.S1)", "подтверждена"), ("XGBoost h22 Kc (T2S4.Kc)", "подтверждена с оговорками"), ("XGBoost h1 S1 (T2S3.S1)", "не подтверждена"),
                              ("T1S5.h1.Z.K1E1 dev", "частично"), ("T1S5.h1.Z.K1E1 full", "воспроизведено"), ("T1S5.h1.Z.K1E1 full", "не воспроизведено")])
    rows = fix_h_ver.read_registry(tmp_path / FL.REGISTRY)
    assert fix_h_ver.registry_status(rows, ("T3S3.h5.S1",))["status"] == "воспроизведено"
    assert fix_h_ver.registry_status(rows, ("T2S4.Kc",))["status"] == "с замечаниями"
    assert fix_h_ver.registry_status(rows, ("T2S3.S1",))["status"] == "не воспроизведено"
    assert fix_h_ver.registry_status(rows, ("T1S5.h1.Z.K1E1",))["status"] == "не воспроизведено"  # «частично» пропущено, последняя строка full — «не воспроизведено»
    assert fix_h_ver.registry_status(rows, ("T1S5.h1.Z.K1E1", "T9.NOPE")) is None  # у одного из id нет строки — «ждёт проверки»
    assert fix_h_ver.registry_status(fix_h_ver.read_registry(tmp_path / "нет.csv"), ("T3S3.h5.S1",)) is None and fix_h_ver.pending(("T3S3.h5.S1",))["status"].startswith("ждёт проверки")


own_registry_status = L8.registry_status_of  # ожидание статуса по реестру — своё чтение csv, код `fix_h_ver` не вызывается


def test_r8_manifest_status_of_new_items_equals_registry():
    """Статус новых версий R8 (T1S5, T2S3.S1, T2S4.Kc, T3S3.h5.S1) и каналов гибрида C8 в манифесте = статус по реестру вердиктов (своё чтение csv, худший по объектам id); нет строки — «ждёт проверки»."""
    reg = FL.registry_latest()
    got = {v["series_id"]: v["verify"]["required"]["status"] for d in DOCS.values() for v in d["versions"] if v["series_id"] in {s for _, _, s, _ in L8.R8_ROLES} - {"T3S2.R2"}}
    assert set(got) == {"T1S5.h1.Z.K1E1", "T2S3.S1", "T2S4.Kc", "T3S3.h5.S1"}
    for sid, st in got.items():
        assert st == own_registry_status([sid], reg), (sid, st)
    for h in FL.HS:
        objs = L8.hybrid_registry_objects(h, reg)
        assert len(objs) == 2, (h, list(objs))  # полный ряд и dev-единица
        assert DOCS[h]["hybrid"]["verify"]["status"] == own_registry_status([f"T4C8H{h}.F", f"T4C8H{h}.unit_h{h}_O"], objs), h
    # мутанты ожидания: подмена последней строки меняет статус; без строки — «ждёт»
    assert own_registry_status(["T2S4.Kc"], {"XGBoost h22 Kc (T2S4.Kc)": "не подтверждена"}) == "не воспроизведено"
    assert own_registry_status(["T2S4.Kc"], {"XGBoost h22 Kc (T2S4.Kc)": "воспроизведено с замечаниями"}) == "с замечаниями"
    assert own_registry_status(["T2S4.Kc"], {"LightGBM h5 S1 (T3S3.h5.S1)": "воспроизведено"}) == "ждёт проверки (R8)"


@pytest.mark.parametrize("h", FL.HS)
def test_consumers_read_hybrid_channel_from_manifest(h):
    """Потребители `stat` (tekushchie и final) берут канал гибрида h из блока действующего манифеста (R8: `T4C8H<h>`; R9: h1 `T4C8H1`, h5 и h22 `T4C9H<h>`): прогноз = ряд блока, не резерв,
    число = блок и = итогу цикла блока (цикл — из id блока); одно определение для обоих."""
    from models_v2.gl3v.stat import final_rows as FR, tek_rows as TR

    import numpy as np

    b = L8.hybrid(h)
    ref, res = (np.sort(L8.frame(L8.ROOT / L8.parquet_of(b), c)["f"].to_numpy()) for c in ("channel", "reserve"))
    for fn in (FR.hybrid, TR.hybrid):
        (fr,), sig = fn(h, "full")
        got = np.sort(fr["f"].to_numpy())
        assert not FR.is_reserve(sig), (h, sig)
        assert len(got) == len(ref) and np.allclose(got, ref, rtol=1e-12, atol=0), (h, sig)  # прогноз — ряд канала из блока
        assert not np.allclose(got, res, rtol=1e-9, atol=0), (h, sig)                          # а не резерв B0
    assert round(b["numbers"]["m17_full"], 4) == L8.report_m17(h, L8.cycle_of(b))


def test_r7_pins_are_the_live_release_or_its_archive():
    """Закрепление R7 не устаревает: пока живые манифесты — R7, их sha = pin; после R8 (R9, …) тот же sha лежит в архиве (проверяет R8-тест выше)."""
    for h in FL.HS:
        if L8.release(h) == 7:
            assert FL.sha(FL.FIX / f"FIX_h{h}.json") == R7_SHA[h], h
    # спецификацию правят до заморозки манифестов (Р7-FIX8): на R7 её sha не закреплён; прежний sha проверяет R8-тест по архиву
    assert L8.release(1) >= 7 and len({L8.release(h) for h in FL.HS}) == 1


# ---- выпуск R9: действующий манифест, спецификация, прежний — архив R8 ----
@pytest.mark.parametrize("h", FL.HS)
def test_r9_hybrid_block_on_three_horizons_from_manifest(h):
    """Канал гибрида R9 в манифесте: h1 — `T4C8H1.F` (HH½, остаётся C8), h5 — `T4C9H5.F` (F5c), h22 — `T4C9H22.F` (HS22); блок чист (sha, числа — независимый пересчёт), число full = итог своего цикла."""
    assert L8.hybrid_problems(h, R9[h], 9) == []  # R9 закрыт: по своему архиву, не по живому манифесту (класс № 178)


def test_r9_roles_from_spec_and_manifest():
    """Роли R9 (`FIX/IZMENENO_R9.md`, (125) Б1): новые/перенесённые версии несут ровно свои роли; спецификация = манифест; HAR-J h22 — точная = простая = рекомендованная `T1c10.J1b`, FINAL — «прежняя точная»;
    HAR-J h5 — точная остаётся FINAL (исключение (92) п. 3, (125) Б1); прежние держатели ролей (R8) — `extra:` без рекомендации."""
    prevs = {h: DOCS[h] for h in FL.HS}
    assert L8.r8_role_problems(R9, prevs, L8.R9_ROLES) == []
    assert L8.spec_problems(L8.spec_rows(R9_SPEC), R9) == []
    assert L8.holders(R9[22]["versions"], "HAR-J", "exact") == L8.holders(R9[22]["versions"], "HAR-J", "recommended") == ["T1c10.J1b"]
    final22 = next(v for v in R9[22]["versions"] if v["series_id"] == "T1-FULL-FINAL")
    assert final22["r4"]["roles"] == [] and final22["role"].startswith("extra:прежняя точная") and not final22["recommended"]
    assert FL.EXC_92 in next(v for v in R9[5]["versions"] if v["series_id"] == "T1-FULL-FINAL")["r4"]["decision"]  # исключение h5 объявлено в решении версии
    assert not any(v["series_id"] == "T1c10.E1" and v["r4"]["roles"] for v in R9[5]["versions"])  # прежняя рекомендованная R9 — справочная


@pytest.mark.parametrize("h", FL.HS)
def test_r9_archive_of_r8_by_commit_name_is_bitwise_to_r8_and_versions_kept(h):
    """Архив R8 под именем коммита действующего манифеста: release 8, в R9 все версии R8 сохранены (sha рядов и числа), спецификация R8 лежит рядом; прежние id R8 не исчезли."""
    arch = FL.ARH / f"FIX_h{h}_{R9[h]['commit'][:8]}.json"
    assert arch.exists() and json.loads(arch.read_text(encoding="utf-8")) == DOCS[h] and DOCS[h]["release"] == 8
    assert FL.reissue_problems(DOCS[h]["versions"], R9[h]["versions"], strict=False) == []
    assert FL.spec_archive(R9[h]).exists()


def test_r9_new_versions_pending_or_backed_by_a_report():
    """Новые версии R9 против архива R8: статус «воспроизведено» / «с замечаниями» — только при строке реестра вердиктов с id; ссылка на решение есть у каждой."""
    new = {sid for h in FL.HS for sid in (v["series_id"] for v in R9[h]["versions"] if FL.key(v) not in {FL.key(o) for o in DOCS[h]["versions"]})}
    assert {sid for _, _, sid, _ in L8.R9_ROLES} - {"T1-FULL-FINAL", "T2U.Kv.r2", "T3S2.R2"} <= new  # новые версии R9 из задания
    for h in FL.HS:
        assert L8.decision_problems(R9[h]["versions"], DOCS[h]["versions"]) == [], h


def test_r9_manifest_status_of_new_items_and_hybrid_equals_registry():
    """Статус новых версий R9 и блока гибрида в действующем манифесте = статус по реестру вердиктов (своё чтение csv, худший по объектам id; для блока — объекты ряда full и dev-единицы цикла из id блока)."""
    if L8.release(1) != 9:
        pytest.skip("действующий выпуск не R9")
    reg = FL.registry_latest()
    new_ids = {sid for h in FL.HS for sid in (v["series_id"] for v in LIVE[h]["versions"] if FL.key(v) not in {FL.key(o) for o in DOCS[h]["versions"]})}
    got = {v["series_id"]: v["verify"]["required"]["status"] for d in LIVE.values() for v in d["versions"] if v["series_id"] in new_ids}
    assert set(got) == new_ids and new_ids
    for sid, st in got.items():
        assert st == own_registry_status([sid], reg).replace("(R8)", "(R9)") or st.startswith("ждёт проверки") and own_registry_status([sid], reg).startswith("ждёт проверки"), (sid, st)
    for h in FL.HS:
        b = LIVE[h]["hybrid"]
        objs = L8.hybrid_registry_objects(h, reg, L8.cycle_of(b))
        assert len(objs) == 2, (h, list(objs))
        assert b["verify"]["status"] == own_registry_status([b["id"], f"T4C{L8.cycle_of(b)}H{h}.unit_h{h}_O"], objs), h
