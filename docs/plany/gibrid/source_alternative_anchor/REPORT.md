# LG/XGB: найдены конкретные validation archives, ранний closed anchor не допущен

Отступление: rg по первичной LG ZAPISKA_GIBRIDU.md для provenance вывел
рядом уже опубликованные старые агрегатные метрики 2019. Новых исходов
не считалось; построчные f/rv/Y не открывались. Числа не переносились
в этот отчёт и при выборе источника не использовались. Root уведомлён.

## LightGBM h1: ранний ES forecast действительно сохранён

LG/data/regen/gl3v_lgbm/nh/h1/N.dev.parquet существует, SHA/schema
в metadata.json. В schema есть date,ticker,rv,f,part,seed,tp,f_es,step.
Прочитаны только date,ticker,part,seed,step с date<2019.
Для каждого seed 42/43/44, part=tr_es, step 2017 сохранены 4267 ключей
04.01–29.12.2016 по 17 бумагам; step 2019 содержит 4301 ключ 2018.
Это не только metadata о существовавшей модели: конкретные тела на диске
есть, но forecast values намеренно не открыты.

Прямые producers: lgbm_nh1/dev.py::save и steps.py::tr_step,
t3/eng.py::make_split. t3c10/fit.py::fit_step — сопоставимый прототип,
а не прямой writer N.dev.
Первая модель fit имеет tp<=31.12.(Y-2); ES целиком год Y-1.
LGBM.fit получает весь eval_set X[es],y[es] и early_stopping;
после выбора best_iteration тот же m.predict создаёт f_es для ES.
Поэтому у step 2017 веса обучены до 2016, но truncation/выбор числа деревьев
использует все ES ответы 2016. Это не before-origin OOF прогноз 2016.
Сохранённые N.dev.json max_tp_fit/ref metadata согласуются с producer.
Описанная в BRIDGE800 причина блокера подтверждена первичными файлами,
а не перенесена из старого отрицательного вывода без проверки.
Нельзя выдать f_es за closed forecast, уже доступный утром соответствующей
строки 2016, или подставить final model, обученную включая ES2016.

## XGBoost: конкретные validation residual files2016/2018

Для каждого h и 17 бумаг существуют:
XG/data/regen/gl3v/XGBTIK/ostatki/T28lxc62gv100/*_h1_2017.parquet;
для h5/h22 — T28lxc62gv25/*_h{5,22}_2017.parquet.
Аналогичные *_2019 содержат validation 2018, не 2019 прогнозные строки.
Такие же ограниченные наборы найдены в period2/ostatki/.
Schema ticker,date,tdate,rv,y,yhat; прочитаны только date,ticker.
204 выбранных файла хешированы без чтения их forecast/target values.

| Validation year | h1 keys | h5 keys | h22 keys |
|---|---:|---:|---:|
|2016|4267|4199|3910|
|2018|4301|4233|3944|

windows.split: tune_train tp<01.01.(Y-1), tune_val=date год Y-1,
tp<01.01.Y; final_train tp<01.01.Y. Остатки — tune_val.
Первичный st29_group.final_group выбирает общий n/точку через
pick_multi(load_per_year(...)). st29_cell.load_per_year включает
curves 2017..Y, то есть при Y2017 также validation 2016. Затем mv на
tune_train предсказывает c.va, и residuals сохраняет выбранный yv.
Производная доля st35_derive.common_parts берёт те же выбранные
параметры/n, отдельные mf/mv, не превращая validation в OOF.
Поэтому 2016 validation residuals не становятся before-origin2016 input.
У 2018 настроечная mv отличается от closed final mf; это primary
identity gate, а не утверждение отсутствия любых копий модели вообще.

## Отдельный положительный архивный кандидат 2018: h5 members

LG/data/regen/gl3v_lgbm/nh/t19e/VAL18_CHLENY.parquet:
четыре view N/O/P/PO × три seed ×4233 date/ticker ключей 2018.
Прочитаны только date,ticker,view,seed; SHA и schema сохранены.
Первичный lgbm_nht5.members.member вызывает train_idx(tp<=31.12.2017),
GF175 fit_on без early stopping, затем predict 2018. Runtime число
деревьев фиксировано, best_iteration не выбирается. SEEDS=(42,43,44),
все три сохраняются; runtime seed pick не найден. Это не готовая ранняя
история 2016 и не доказательство as-of доступности hyperparameters.
Установлен отдельный primary HP-clock blocker: h5v.load ->
lgbm_t19.h5.spec_of -> t3s2.spec_of с STATE hp=common берёт hy['2022']
для всех лет. us.lgbc.spec_of -> t3c5.fit.spec_of('U5','full') ->
hp_ext строит HP2022 медианой выборов2018–2021. Числа HP не читались.
Поэтому один лишь train-cut<=2017 не даёт ex-ante HP availability2018.
val18.run сохраняет все четыре члена до select смеси; выбор N+O имеет
раскрытый post-selection provenance. Нельзя объявить архив уже чистым
fixed closed aggregate без отдельного component identity gate.
Дополнительно chain.pool_of режет по будущей зрелостиtp<=31.12.2018,
а chain.anchors_of использует current-day RV. Origin grid/missingness,
feature clock и соответствие закрытому aggregate ещё не доказаны.
Никакие значения G и смесь здесь не извлекались.

## Граница поиска и конкретное решение

Focused LG data/regen filename search oof/OOF/train*pred/calibr/ZIP
не дал дополнительных путей. XG поиск нашёл перечисленные validation
остатки, а не доказывает всеобщее отсутствие OOF. Raw caches/все модели
и другие диски не декодировались. Закрытое обучение не воспроизводилось.

2016 конкретные candidate gates: LG tr_es и XGB residuals — FAIL
before-origin selection clock; forecast admission=false.
2018 h5 members — найденный metadata artifact с FAIL ex-ante HP clock;
origin grid/feature-clock/closed identity также не доказаны. Не заменяет
2016 историю и не допускается по одному train-cut.
HARJ_QUARTER не переименован в closed annual; own-only финал не навязывается.

CHECK: python3 docs/plany/gibrid/source_alternative_anchor/audit.py

Независимый reserve review PASS: source_alternative_anchor_review/VERDICT.md.
Сверены 2 LG, 204 XGB и 26 producer sources; 102 period2 остатка побитно
равны обычным копиям. Оба selection-clock блокера подтверждены, admission false.
