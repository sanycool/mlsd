import importlib.metadata
import json

from src.common import ROOT, digest, source_version, write_json


def table(rows, columns):
    def fmt(x):
        return f"{x:.4f}" if isinstance(x, float) else str(x)
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |",
                      *["| " + " | ".join(fmt(r.get(c, "—")) for c in columns) + " |" for r in rows]])


def make_report():
    def read(name):
        return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))
    selection, offline, bench, update, incident = [read(name) for name in
        ["selection.json", "offline.json", "benchmark.json", "retraining.json", "incident.json"]]
    tests = [{"model": key, **value} for key, value in offline["test"].items()]
    splits = [{"part": name, **r} for name, r in read("splits.json").items()]
    delta = offline["paired_block_bootstrap"]
    text = f"""# Отчёт: прогноз срока доставки

Этот файл создан командой `python run.py`; все таблицы рассчитаны кодом.

## Данные и выборки

Seed 2026. Только distance_km, warehouse_load, rain; скрытый шум и будущая доставка исключены.
Границы полуоткрытые, UTC. Зрелость определяется label_ready_at на зафиксированный snapshot.

{table(splits, ['part', 'start_inclusive', 'end_exclusive', 'snapshot', 'total', 'mature', 'excluded_immature'])}

## Выбор до открытия теста

{table(selection['candidates'], ['model', 'valid_mae_hours', 'predict_p95_ms', 'fit_seconds', 'pickle_bytes'])}

Выбрана `{selection['chosen']}`: первая по сложности модель в пределах 0,05 ч от лучшей MAE валидации
при p95 ≤ 100 мс. Срок обучения измерен, checkpoint не нужен: нет длительного обучения.
Медиана игнорирует маршрут; линейная модель учитывает расстояние, загрузку и дождь;
бустинг допускает нелинейности, но генератор задаёт линейный закон и усложнение не оправдано.

## Закрытый тест

{table(tests, ['model', 'n', 'positive_targets', 'mae_hours', 'underestimated_n', 'underestimate_mean_all_hours', 'underestimate_mean_conditional_hours', 'underestimate_p95_hours', 'coverage_90', 'mean_interval_width_hours'])}

Выигрыш MAE (медиана минус выбранная модель): {delta['baseline_minus_candidate_hours']:.4f} ч,
95% ДИ [{delta['ci95'][0]:.4f}; {delta['ci95'][1]:.4f}] ч.
Парный бутстрэп: {delta['repeats']} повторов, единица — целый день UTC, блоков {delta['blocks']}.
Всего 7 дней теста: оценка междневной неопределённости ограничена малым числом блоков.
Положительные цели здесь — все сроки > 0, отдельного положительного класса у регрессии нет.

90%-й интервал — split conformal на отдельной зрелой калибровке ({selection['calibration_n']} заказов),
радиус {selection['conformal_radius_hours']:.4f} ч. Ширина около 10 ч соотносится с шумом σ=3 ч;
интервал не гарантирует доставку каждого заказа, покрытие под дрейфом не гарантировано.
Заранее заданные срезы и размеры — [slices.csv](slices.csv), построчные прогнозы — [test_predictions.csv](test_predictions.csv).

## Оптимизация и сервис

Линейный sklearn Pipeline свёрнут в JSON: коэффициенты стандартизации включены в веса,
сохранены медианы imputer, словарь дождя, схема, интервал и версии данных/кода.
Максимальное расхождение прогнозов: {bench['max_prediction_difference']:.3g} ч.

{table(bench['measurements'], ['mode', 'n', 'mae_hours', 'artifact_bytes', 'rss_before_bytes', 'rss_after_bytes', 'model_python_peak_bytes', 'median_ms', 'p95_ms', 'model_only_median_ms', 'model_only_p95_ms', 'completed_rps', 'errors'])}

По правилу сравнения выбрана среда `{bench['chosen']}`. Микрооптимизация сохраняется как проверенный
эквивалентный артефакт даже при отсутствии выигрыша полного HTTP-запроса.
Нагрузка {bench['rps']} запросов/с, прогрев {bench['benchmark']['warmup']},
{bench['benchmark']['repeats']} повтора по {bench['benchmark']['requests_per_repeat']} запросов.
Потоки математики: 1. Граница задержки: от планового времени отправки до чтения HTTP-ответа,
включая ожидание клиента, получение признаков, преобразования, прогноз и JSON.
Микрозамер модели приведён отдельно; HTTP-таймер не содержит tracemalloc.
RSS — общий процесс клиента/сервера; tracemalloc показывает Python-память модели, а не пик всей native-памяти.
Стенд: `{bench['machine']}`. **На машине замера; на другой — иначе.**
Сырые данные — [http_timings.csv](http_timings.csv), [model_timings.csv](model_timings.csv).

## Выпуск и инцидент

Успешная тень и выпуск до 100%: {incident['clean_promotion_executed']}.
Назначение устойчиво по SHA-256 user_id, доли 10% → 50% → 100%.
Окна накапливаются до 1000 запросов кандидата; каждую ступень подтверждают два здоровых окна.
При >1% ошибок или p95>100 мс в двух достаточных окнах выполняется автоматический откат.
В кандидате воспроизведено удаление distance_km. Первый сигнал после {incident['observations_to_first_signal']} ошибочного наблюдения.
Журнал двух плохих окон: [release_incident.json](release_incident.json).
Восстановлено {incident['recovery']['recovery_requests']} запросов, максимальное расхождение
с прежней моделью {incident['recovery']['max_difference']}.
Данные, преобразования и модель возвращены одним указателем на комплект.

Выпуск — локальная симуляция, время потока виртуальное (20 rps), повторы запросов усиливают нагрузку
для технической проверки. Фактическая производительность доказывается отдельным HTTP-замером.
Все запросы — [release_requests.csv](release_requests.csv), успешные переходы — [release_clean.json](release_clean.json).

## Мониторинг и обновление

Сразу проверяются ошибки/пропуски/задержка и PSI расстояния; качество — только по закрытым
когортам дня прогноза через 168 ч + 1 ч после конца дня. Доля готовых меток сохраняется.
В день 8 воспроизведения расстояния меняются с U(0,1000) на U(700,1000).
Дрейф запускает проверку контракта и ожидание зрелой MAE, а не вывод о падении качества.
Результат: [monitoring.json](monitoring.json), [cohort_monitoring.csv](cohort_monitoring.csv).

Выполнен один цикл переобучения на новых зрелых метках. Последняя неделя потока — новый holdout,
старый финальный тест не используется. Владелец решения — автор лабораторной в роли ML-инженера.
Проверены MAE, неухудшение с ДИ, срезы, покрытие/ширина интервала и тот же HTTP-бюджет.
Решение: `{update['action']}`, проверки: `{update['decision']['checks']}`.
Набор обязательных срезов общий с исходной оценкой. Отсутствие среза или менее 80 заказов
означает недостаток данных и блокирует допуск кандидата.

{table(update['mandatory_slices'], ['slice', 'n', 'status', 'mae_hours', 'coverage_90', 'mean_interval_width_hours'])}

При успешном допуске выполняются тень и канарейка обновления: [retrain_release.json](retrain_release.json).
Активный комплект после цикла: `{update['active_after']}`. Неуспех допуска не вызывает замену модели.
Подробности: [retraining.json](retraining.json), [retrain_http_timings.csv](retrain_http_timings.csv).

## Ограничения

Это учебная симуляция с синтетическими данными. Она проверяет контракты и инженерный цикл,
но не пользу для покупателей. Требуется отдельный A/B-тест. Реальное сетевое хранилище,
многомашинное масштабирование, длительные сезонные эффекты и большая эксплуатационная нагрузка не проверялись.
"""
    (ROOT / "reports/REPORT.md").write_text(text, encoding="utf-8")
    versions = {name: importlib.metadata.version(name) for name in [
        "numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl", "psutil", "pytest"]}
    artifacts = ROOT / "artifacts"
    write_json(artifacts / "manifest.json", {"seed": 2026, "code_sha256": source_version(),
        "config_sha256": digest(ROOT / "configs/experiment.json"), "dependencies": versions,
        "files": {p.name: digest(p) for p in artifacts.glob("*") if p.is_file() and p.name != "manifest.json"},
        "data_checksums": json.loads((ROOT / "data/generated/checksums.json").read_text())})
    write_json(ROOT / "reports/reproducibility.json", {"source_sha256": source_version(), "dependencies": versions,
        "artifacts": {p.name: digest(p) for p in (ROOT / "artifacts").glob("*") if p.is_file()},
        "data": json.loads((ROOT / "data/generated/checksums.json").read_text())})
