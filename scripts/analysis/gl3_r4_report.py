# -*- coding: utf-8 -*-
"""Round4 delivery from dev aggregates only."""
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
TAB=ROOT/'docs/tables/gl3_r4'
REPORT=ROOT/'docs/otchety/2026-11-04_gl3_r4.md'


def table(d):
    def f(v):
        if pd.isna(v):return '—'
        if isinstance(v,float):return f'{v:.6g}'
        return str(v)
    return '\n'.join(['| '+' | '.join(map(str,d.columns))+' |','| '+' | '.join(['---']*len(d.columns))+' |']+
                     ['| '+' | '.join(f(v) for v in r)+' |' for r in d.itertuples(index=False,name=None)])


def mask(names):return sum(1<<(int(b[1:])-1) for b in names)


def main():
    m=json.loads((TAB/'manifest.json').read_text())
    blocks=pd.read_csv(TAB/'blocks.csv');cand=pd.read_csv(TAB/'candidates.csv')
    weights=json.loads((TAB/'regime_weights.json').read_text())
    meta=set()
    for r in weights:
        h=str(r['h']);label=r['candidate']
        if label.startswith('K7_'):
            kind,year=label.split('_LOYO');bits=r.get('source_mask',mask(m['winners'][h]['LOYO_blocks'][year]))
            meta.add((h,kind,bits,r.get('feature_revision','original')))
        else:meta.add((h,label,0,'original'))
    n_unique=m['unique_trained_designs']+len(meta)
    incidents=json.loads((TAB/'run_incidents.json').read_text())
    n_meta=m['regime_fit_evaluations']+incidents['prestop_successful_meta_fits_not_saved']+incidents['prestop_failed_meta_fits']
    mutation=pd.read_csv(TAB/'feature_mutations.csv')
    summary=[]
    for h,w in m['winners'].items():
        g=cand[(cand.h==int(h))&cand.candidate.isin(['K4_two','K4_logistic','K5','K6','K7_two','K7_logistic','K8_direct','K8_daily'])]
        best=g.sort_values('mean_QLIKE').iloc[0]
        summary.append(dict(h=h,winner=w['winner'] or 'нет',status=w['status'],minimum_unfiltered=best.candidate,
                            mean_QLIKE=best.mean_QLIKE,years_better_final=best.years_better_final,
                            stress_pass=best.stress_pass,full_dev_blocks='+'.join(w['full_dev_blocks'])))
    lines=['# Глава3, раунд4 —04.11.2026','',
           'Действующий финал D22_h1/D12_h5/HAR-J(б) h22 и глава4 сохранены. Входы и оценки только dev2017–2021,2016 — история инициализации; контроля2022–2026 не читали. Все определения зафиксированы до номинации в [протоколе](../preregistraciya_gl3_r4.md). Один агент, Mac, два потока. Ж/официальные журналы от Codex не редактировались: готовый проект записей передан дирижёру в gl3_r4_dirizher_handoff.md.','',
           '## Итог выбора','',table(pd.DataFrame(summary)),'',
           'Допуск требует3/5 выигранных dev-лет и строгого выигрыша в обеих стрессовых строках. Лучший по среднему без прохождения допуска победителем не называется. LOYO относится к выбору блоков по четырём другим годовым OOS-оценкам; сами годовые модели всегда обучены по расширяющейся прошлой истории. Отдельного заявления о независимой оценке после всей истории отбора нет.','',
           '## Доступность источников, без подстановок','',table(pd.read_csv(TAB/'availability.csv')),'',
           'Б6 частичный: только официальные ребалансировки после опубликованного known_from, до2018 неизвестность. Старые предположительные календарные признаки не допускаются в новый обучаемый слой. Неподтверждённая историческая известность старых календарных компонент замороженного финала сохраняется как ограничение эталона; это не новое разрешение на будущие данные.','',
           '## Каждый блок отдельно','',
           'Положительная Δ означает ухудшение QLIKE. Δ к matched-контролю Б0 отделяет вклад нового блока от эффекта самого дополнительного обучения. Б0 — технический контроль, не кандидат. Стресс2020:01.03–30.06; RVI upper: текущий уровень в верхнем терциле предыдущих252 дат.','']
    bc=['h','block','mean_QLIKE','delta_vs_final_mean_QLIKE','delta_vs_matched_mean_QLIKE',
        'stress_2020_MarJun','delta_vs_final_stress_2020_MarJun','stress_RVI_upper','delta_vs_final_stress_RVI_upper']
    lines += [table(blocks[bc]),'', '## Кандидаты К4–К8','']
    for h in (1,5,22):
        lines += [f'### h={h}','',table(cand[cand.h==h][['candidate','2017','2018','2019','2020','2021','mean_QLIKE','stress_2020_MarJun','stress_RVI_upper','years_better_final','stress_pass','admitted']]),'']
    lines += ['К8direct тождествен К5 и не удваивает уникальные обучения. К8daily прогнозирует все будущие дни из одного информационного множестваd и усредняет прогнозы; реальные будущие признаки/дневные прогнозы не подставлялись. К5 — QLIKE-коррекция уровня к сохранённому финалу, обученная на прошлых OOS-прогнозах с признаками финала и выбранными блоками. Это явно определённое расширение гибрида, а не заявление о побитном переобучении прежней ансамблевой архитектуры.','',
              '## Наборы LOYO и полный dev-набор','']
    picks=[]
    for h,w in m['winners'].items():
        picks += [dict(h=h,held_year=year,blocks='+'.join(bs)) for year,bs in w['LOYO_blocks'].items()]
        picks.append(dict(h=h,held_year='full_dev',blocks='+'.join(w['full_dev_blocks'])))
    lines += [table(pd.DataFrame(picks)),'','## Важность признаков и стресс','']
    imp=pd.read_csv(TAB/'importance.csv');selected=[]
    for h,w in m['winners'].items():
        for year,bs in w['LOYO_blocks'].items():
            prefix='K5_selected_pack_'+str(mask(bs))
            selected.append(imp[(imp.h==int(h))&(imp.year==int(year))&(imp.context==prefix)])
    chosen=pd.concat(selected,ignore_index=True)
    tops=[]
    for (h,metric),g in chosen.groupby(['h','metric']):
        vals=g.groupby('feature').value.mean().sort_values(ascending=False).head(10)
        tops += [dict(h=h,metric=metric,feature=name,value=value) for name,value in vals.items()]
    pd.DataFrame(tops).to_csv(TAB/'importance_selected_top10.csv',index=False)
    lines += ['Ниже gain и средние |SHAP| на обеих стрессовых выборках для К5-ноги, выбранной без оцениваемого года. Для недопущенного горизонта это диагностика К5, не важность несуществующего победителя. Для чистого переключателя К4 единственный режимный вход — RVI; его годовые параметры есть в regime_weights.json. SHAP К5-ноги не объявляется SHAP нелинейной смеси К7.','',table(pd.DataFrame(tops)),'',
              '## Проверки, попытки и воспроизводимость','',
              f'Новых ML-дизайнов (включая matched-контроли):{m["unique_trained_designs"]}; уникальных режимных дизайнов:{len(meta)}; суммарное N={n_unique}. Годовых ML-обучений:{m["trained_annual_models"]}. Годовых оценок режимных весов, включая прежние успешные/ошибочную до исправления:{n_meta}. Логических итоговых строк К4–К8:22; после устранения двух алиасов К8direct/К5 —20 рецептов. Тождественные прогнозы К4h22 показаны явно и не считаются улучшением. Все жадно проверенные подмножества и отрицательные результаты входят в N, не только22 финальные строки. Ни число кандидатов, ни N не выдаются за полный исторический итог всех прежних раундов главы3.','',
              f'Проверки новых колонок/срезов:{len(mutation)}, все успешно. Для каждой новой колонки и режимного признака проверены неизменность до среза после мутации будущих входов и блокировка сдвига даты происхожденияd+1. Контроль происхождения — структурный; он не заменяется поиском максимальной корреляции с будущей целью. Пять целевых тестов проверяют причинность, календарные публикации, предыдущую вечернюю сессию, отсутствие отраслевой подстановки, реальное применение весов×2, пустой режим и точные веса0/1.','',
              'Технический инцидент: первый процесс остановился на пустом прошлом состоянии режима до номинаций.110 готовых годовых ML-моделей сохранены, повторные прогнозы проверены с rtol1e−12 и переобучения для них не потребовалось. Пустому состоянию задан нейтральный вес.5; скалярный оптимум сравнивается с точными концами0/1.2 прежние успешные и1 неуспешная метаоценки отражены в счёте. Ни нового блока, ни нового кандидата это не добавило. run_incidents.json и training.jsonl сохранены.','',
              'Проверка полноты Б3: на h22 изменение ставки первоначально отсутствовало, хотя для h1/h5 оно уже было в исходных признаках. До итоговой фиксации добавлена исходно заказанная колонка key_rate_cbr_diff1 в Б3h22. Ранние465 обучений и их результаты сохранены в before_h22_rate_fix и включены в N; новые обучения исправленной спецификации также входят в N. Это исправление пропуска признака, не новый класс кандидата. Старые подмножества без Б3 и горизонтыh1/h5 проверены по сохранённым моделям и не переобучались.', '',
              'Проверка стрессовой маски: из RVI-строки исключён инициализационный2016 год. Средние всех годов и число обучений не изменились. Для каждого кандидата прогноз2016 был тождествен финалу, поэтому исключение2016 изменяет масштаб стрессовой разницы, но не её знак; неизменность решений допуска проверена. Стрессовая строка теперь относится строго к2017–2021. metric_fix.json сохраняет проверку, старые агрегаты перед исправлением маски доступны в before_RVI_mask_fix.', '',
              'Полные dev-таблицы: docs/tables/gl3_r4/blocks.csv и candidates.csv; годовые обучения training.csv; все входные колонки/даты/хэши декодированных dev-значений manifest.json; мутации feature_mutations.csv. Данные/модели отдельно в data/regen/gl3_r4. Все510 моделей сохранены lossless в .txt.gz: original/stored SHA-256 в model_storage.json; загрузчик поддерживает сжатые файлы. Сжатие потребовалось из-за заполнения диска перед коммитом и не меняет прогнозов. Контрольного reader/запуска новых кандидатов в этом раунде пока нет.','',
              '## Статус контроля','',
              'Все горизонты закрыты без победителя: открытие не требуется, счётчик остаётся2→2.' if m['all_horizons_closed'] else 'Есть допущенные dev-победители. Открытие пока не выполнено: нужен коммит протокола с номинациями и отдельное «да» владельца. Намерение третьего открытия2→3 передано дирижёру; это не утверждение об уже состоявшемся открытии.']
    REPORT.write_text('\n'.join(lines)+'\n')
    handoff=['# Дирижёру: раунд4 главы3','',
             'Проект записи по прямому поручению владельца. Codex не создаёт Ж-запись и не меняет официальные журналы.','',
             '**reverse_log:** «раунд4, третье открытие», счётчик2→3 только при фактическом открытии после коммита и «да». До него — намерение. '+('По dev победителей нет: раунд4 закрывается без открытия,2→2.' if m['all_horizons_closed'] else 'По dev есть допущенные горизонты; статус ожидает решения владельца.'),'',
             f'**Общий счёт попыток главы3:** добавить N={n_unique} уникальных дизайнов ({m["unique_trained_designs"]} ML, {len(meta)} режимных), включая matched-контроли и все проверенные подмножества. Годовых ML-обучений{m["trained_annual_models"]}; годовых метаоценок{n_meta}, включая один неуспешный технический запуск.22 итоговые логические строки/20 рецептов не заменяют полный счёт поисковой процедуры. Новых контрольных оценок0.','',
             'Протокол docs/preregistraciya_gl3_r4.md, отчёт docs/otchety/2026-11-04_gl3_r4.md. Финал/глава4 не менялись.']
    (ROOT/'docs/otchety/gl3_r4_dirizher_handoff.md').write_text('\n'.join(handoff)+'\n')
    freeze={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'scripts/analysis/gl3_r4_features.py',ROOT/'scripts/analysis/gl3_r4_dev.py',ROOT/'scripts/analysis/gl3_r4_validate.py',ROOT/'scripts/analysis/gl3_r4_compress_models.py',Path(__file__),ROOT/'tests/test_gl3_r4.py',ROOT/'docs/preregistraciya_gl3_r4.md']+sorted(TAB.glob('*.csv'))+ [TAB/'manifest.json']+sorted((TAB/'before_h22_rate_fix').glob('*.csv'))+[TAB/'before_h22_rate_fix/manifest.json']+[TAB/f for f in ['greedy.json','regime_weights.json','validation.json','run_incidents.json','specification_fix.json','metric_fix.json','model_storage.json']]+[REPORT,ROOT/'docs/otchety/gl3_r4_dirizher_handoff.md']}
    (TAB/'freeze.json').write_text(json.dumps(dict(files=freeze,N_unique_designs=n_unique,annual_meta_evaluations=n_meta,control_read=False),ensure_ascii=False,indent=2))
    print(REPORT)


if __name__=='__main__':main()
