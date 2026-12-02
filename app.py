"""Streamlit: инференс сохранённой Ridge и EDA из домашнего задания."""

from datetime import date
import csv
from io import BytesIO
from pathlib import Path
import pickle
from urllib.request import urlopen
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
import streamlit as st


MODEL_PATH = Path(__file__).resolve().parent / "model.pickle"
TRAIN_URL = (
    "https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/"
    "main/Hometasks/HT1/cars_train.csv"
)
INPUT_COLS = [
    "year", "km_driven", "mileage", "engine", "max_power", "seats",
    "fuel", "seller_type", "transmission", "owner",
]
NUMERIC_COLS = INPUT_COLS[:6]
UNIT_COLS = ["mileage", "engine", "max_power"]
IMPUTE_COLS = ["mileage", "engine", "max_power", "seats"]
MAX_CSV_BYTES = 5 * 1024 * 1024
MAX_CSV_ROWS = 10_000
LABELS = {
    "CNG": "CNG — сжатый газ", "Diesel": "Дизель", "LPG": "LPG — сжиженный газ",
    "Petrol": "Бензин", "Dealer": "Дилер", "Individual": "Частное лицо",
    "Trustmark Dealer": "Сертифицированный дилер", "Automatic": "Автоматическая",
    "Manual": "Механическая", "First Owner": "Первый владелец",
    "Second Owner": "Второй владелец", "Third Owner": "Третий владелец",
    "Fourth & Above Owner": "Четвёртый и последующие владельцы",
    "Test Drive Car": "Автомобиль для тест-драйва",
}


@st.cache_resource(show_spinner=False)
def load_artifacts():
    # Загружаем только доверенный файл проекта, а не пользовательские pickle.
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        with MODEL_PATH.open("rb") as file:
            artifacts = pickle.load(file)
    required = {"model", "encoder", "medians", "cat_cols", "feature_names"}
    if not isinstance(artifacts, dict) or not required.issubset(artifacts):
        raise ValueError("В model.pickle отсутствуют необходимые объекты.")
    model = artifacts["model"]
    if list(model.feature_names_in_) != list(artifacts["feature_names"]):
        raise ValueError("Порядок признаков модели не совпадает с feature_names.")
    if list(artifacts["encoder"].feature_names_in_) != list(artifacts["cat_cols"]):
        raise ValueError("Порядок категорий не совпадает с encoder.")
    if len(model.named_steps["ridge"].coef_) != len(artifacts["feature_names"]):
        raise ValueError("Число коэффициентов не совпадает с числом признаков.")
    return artifacts


def parse_unit_numbers(series):
    """Как в ячейке 26: берём первый токен и приводим к float."""
    return pd.to_numeric(
        series.astype("string").str.split().str[0], errors="coerce"
    ).astype(float)


def prepare_inputs(raw, artifacts):
    """Возвращает 23 признака в порядке обучения и сообщения для пользователя."""
    if raw.empty:
        raise ValueError("Нет строк для прогнозирования.")
    if raw.columns.duplicated().any():
        raise ValueError("Названия столбцов не должны повторяться.")
    missing = [col for col in INPUT_COLS if col not in raw.columns]
    if missing:
        raise ValueError("Отсутствуют обязательные столбцы: " + ", ".join(missing))
    data = raw.loc[:, INPUT_COLS].copy()
    notes = []
    # Номер строки — позиция в таблице, независимо от пользовательского индекса.
    def fail_rows(mask, message):
        if mask.any():
            rows = ", ".join(str(i + 1) for i in np.flatnonzero(mask.to_numpy())[:8])
            raise ValueError(f"{message} Строки данных: {rows}.")

    for col in NUMERIC_COLS:
        original = data[col]
        blank = original.isna() | original.astype("string").str.strip().eq("").fillna(False)
        # В исходном train есть строка " bhp" без числа. Ноутбук считает её
        # пропуском (errors='coerce'); сохраняем эту семантику при инференсе.
        bare_units = {"mileage": ["kmpl", "km/kg"], "engine": ["CC"], "max_power": ["bhp"]}
        if col in bare_units:
            blank |= original.astype("string").str.strip().isin(bare_units[col])
        numeric = (
            parse_unit_numbers(original) if col in UNIT_COLS
            else pd.to_numeric(original.mask(blank), errors="coerce").astype(float)
        )
        fail_rows(~blank & numeric.isna(), f"{col}: ожидается число.")
        fail_rows(numeric.notna() & ~np.isfinite(numeric), f"{col}: число должно быть конечным.")
        if col in IMPUTE_COLS:
            if blank.any():
                notes.append(
                    f"{col}: {int(blank.sum())} пропуск(ов) заполнено сохранённой "
                    f"медианой {artifacts['medians'][col]:g}."
                )
            numeric = numeric.fillna(artifacts["medians"][col])
        else:
            fail_rows(numeric.isna(), f"{col}: пропуски недопустимы.")
        data[col] = numeric

    # Широкие границы защищают от опечаток и численного переполнения.
    bounds = {
        "year": (1886, date.today().year + 1), "km_driven": (0, 100_000_000),
        "mileage": (0, 1000), "engine": (1, 100_000),
        "max_power": (0, 10_000), "seats": (1, 100),
    }
    for col, (low, high) in bounds.items():
        fail_rows(~data[col].between(low, high), f"{col}: допустим диапазон {low}–{high}.")
    for col in ["year", "seats"]:
        fail_rows(data[col] % 1 != 0, f"{col}: ожидается целое число.")
    # В ноутбуке engine и seats приводятся к int после заполнения пропусков.
    data[["engine", "seats"]] = data[["engine", "seats"]].astype(int)
    for col in ["fuel", "seller_type", "transmission", "owner"]:
        data[col] = data[col].astype("string").str.strip()
        fail_rows(data[col].isna() | data[col].eq(""), f"{col}: укажите категорию.")

    encoder = artifacts["encoder"]
    for col, categories in zip(artifacts["cat_cols"], encoder.categories_):
        unknown = data.loc[~data[col].isin(categories), col].unique()
        if len(unknown):
            values = ", ".join(map(str, unknown[:5]))
            notes.append(
                f"{col}: неизвестные категории ({values}). Сохранённый encoder "
                "закодирует их нулями, как базовую категорию; прогноз менее надёжен."
            )
    with warnings.catch_warnings():
        # То же событие уже пояснено в интерфейсе через notes.
        warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)
        encoded = encoder.transform(data[artifacts["cat_cols"]])
    features = pd.concat([
        data.drop(columns=artifacts["cat_cols"]),
        pd.DataFrame(
            encoded, columns=encoder.get_feature_names_out(artifacts["cat_cols"]),
            index=data.index,
        ),
    ], axis=1)
    return features.loc[:, artifacts["feature_names"]], notes


def predict_cars(raw, artifacts):
    features, notes = prepare_inputs(raw, artifacts)
    predictions = artifacts["model"].predict(features)
    if not np.isfinite(predictions).all():
        raise ValueError("Модель вернула неконечные значения. Проверьте входные данные.")
    if (predictions < 0).any():
        notes.append(
            "Модель вернула отрицательную цену для некоторых строк. Это ограничение "
            "линейной регрессии: такая оценка непригодна. Значение оставлено без обрезки."
        )
    return predictions, notes


def read_input_csv(content):
    if len(content) > MAX_CSV_BYTES:
        raise ValueError("CSV должен быть не больше 5 МиБ.")
    # nrows ограничивает память; utf-8-sig также поддерживает BOM из Excel.
    data = pd.read_csv(BytesIO(content), encoding="utf-8-sig", nrows=MAX_CSV_ROWS + 1)
    if len(data) > MAX_CSV_ROWS:
        raise ValueError("В одном CSV допустимо не более 10 000 строк.")
    # pandas автоматически переименовывает дубли заголовков — проверяем оригинал.
    header = next(csv.reader(content.decode("utf-8-sig").splitlines()), [])
    if len(header) != len(set(header)):
        raise ValueError("Названия столбцов CSV не должны повторяться.")
    return data


def prepare_eda(raw, medians):
    """Ячейки 19–34 ноутбука; медианы берём из pickle, не вычисляем заново."""
    features = raw.columns.drop("selling_price")
    data = raw.drop_duplicates(subset=features, keep="first").reset_index(drop=True).copy()
    for col in UNIT_COLS:
        data[col] = parse_unit_numbers(data[col])
    data = data.drop(columns="torque")
    data[IMPUTE_COLS] = data[IMPUTE_COLS].fillna(medians)
    data[["engine", "seats"]] = data[["engine", "seats"]].astype(int)
    return data


@st.cache_data(ttl=3600, show_spinner=False)
def load_train_data():
    with urlopen(TRAIN_URL, timeout=15) as response:
        raw = pd.read_csv(response)
    required = set(INPUT_COLS) | {"name", "torque", "selling_price"}
    if not required.issubset(raw.columns) or raw.empty:
        raise ValueError("Источник train имеет неожиданный формат.")
    data = prepare_eda(raw, load_artifacts()["medians"])
    if data.select_dtypes(include="number").isna().any().any():
        raise ValueError("После обработки train остались пропуски.")
    return data, len(raw)


def show_notes(notes):
    for note in notes:
        st.warning(note)


def prediction_tab(artifacts):
    st.subheader("Оцените стоимость автомобиля")
    st.caption("Цена — в единицах selling_price исходного датасета, без пересчёта в рубли.")
    category_options = dict(zip(artifacts["cat_cols"], artifacts["encoder"].categories_))

    def category(col, label, default):
        options = category_options[col].tolist()
        return st.selectbox(
            label, options, index=options.index(default), key=col,
            format_func=lambda value: LABELS.get(value, str(value)),
        )

    with st.form("car_form"):
        left, right = st.columns(2)
        with left:
            year = st.number_input("Год выпуска", 1886, date.today().year + 1, 2015, key="year")
            km = st.number_input("Пробег, км", 0, 100_000_000, 60_000, step=1000, key="km_driven")
            mileage = st.number_input(
                "Топливная экономичность, км/л или км/кг", 0.0, 1000.0,
                float(artifacts["medians"]["mileage"]), step=0.1, key="mileage",
            )
            engine = st.number_input(
                "Объём двигателя, см³", 1, 100_000, int(artifacts["medians"]["engine"]),
                step=50, key="engine",
            )
            power = st.number_input(
                "Мощность двигателя, bhp", 0.0, 10_000.0,
                float(artifacts["medians"]["max_power"]), step=1.0, key="max_power",
            )
        with right:
            seats = category("seats", "Количество посадочных мест", 5)
            fuel = category("fuel", "Тип топлива", "Petrol")
            seller = category("seller_type", "Тип продавца", "Individual")
            transmission = category("transmission", "Коробка передач", "Manual")
            owner = category("owner", "Категория владельца", "First Owner")
        submitted = st.form_submit_button("Предсказать стоимость", type="primary")
    if submitted:
        raw = pd.DataFrame([dict(
            year=year, km_driven=km, mileage=mileage, engine=engine, max_power=power,
            seats=seats, fuel=fuel, seller_type=seller, transmission=transmission, owner=owner,
        )])
        try:
            predictions, notes = predict_cars(raw, artifacts)
            st.metric("Прогноз стоимости", f"{predictions[0]:,.2f}".replace(",", " "))
            show_notes(notes)
        except ValueError as exc:
            st.error(str(exc))
    st.warning(
        "Прогноз — приблизительная оценка. На test только 26,9% прогнозов отличаются "
        "от реальной цены не более чем на 10%. Это не гарантия точности для вашего автомобиля."
    )

    st.divider()
    st.subheader("Пакетный прогноз из CSV")
    st.write(
        "UTF-8, разделитель — запятая, до 5 МиБ и 10 000 строк. "
        "Обязательные столбцы: " + ", ".join(f"`{col}`" for col in INPUT_COLS) + "."
    )
    st.caption(
        "Категории в CSV указываются на английском, как в исходных данных. "
        "mileage, engine и max_power можно передать числом или с единицами исходного "
        "датасета (например, 19.37 kmpl, 1248 CC, 81.86 bhp). "
        "Пустые mileage, engine, max_power и seats заполняются медианами train. "
        "name, torque и другие дополнительные столбцы сохраняются в результате, но не используются моделью."
    )
    template = pd.DataFrame([dict(
        year=2015, km_driven=60000, mileage=19.37, engine=1248, max_power=81.86,
        seats=5, fuel="Petrol", seller_type="Individual", transmission="Manual", owner="First Owner",
    )])[INPUT_COLS]
    st.download_button(
        "Скачать пример CSV", template.to_csv(index=False).encode("utf-8-sig"),
        "cars_example.csv", "text/csv", key="example_csv",
    )
    upload = st.file_uploader("Выберите CSV с автомобилями", type=["csv"], max_upload_size=5)
    if upload is not None:
        try:
            raw = read_input_csv(upload.getvalue())
            if "predicted_price" in raw.columns:
                raise ValueError("Удалите существующий столбец predicted_price перед загрузкой.")
            predictions, notes = predict_cars(raw, artifacts)
        except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
            st.error(f"Не удалось обработать CSV: {exc}")
        else:
            result = raw.copy()
            result["predicted_price"] = predictions
            st.success(f"Готово: {len(result)} прогноз(ов).")
            show_notes(notes)
            st.dataframe(result.head(100), hide_index=True, width="stretch")
            st.caption("Показаны первые 100 строк. В скачиваемом файле — все строки.")
            st.download_button(
                "Скачать результаты", result.to_csv(index=False).encode("utf-8-sig"),
                "cars_predictions.csv", "text/csv", key="predictions_csv",
            )


def display_figure(fig):
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def eda_tab():
    st.subheader("Тренировочная выборка")
    st.caption("Реальные данные из ноутбука; тестовая выборка в EDA приложения не используется.")
    try:
        with st.spinner("Загружаем train и готовим графики…"):
            data, original_count = load_train_data()
    except Exception as exc:
        st.error("Не удалось загрузить данные для EDA. Проверьте доступ к источнику и повторите попытку.")
        st.caption(f"Причина: {exc}")
        st.markdown(f"[Исходный CSV]({TRAIN_URL})")
        if st.button("Повторить загрузку EDA"):
            load_train_data.clear()
            st.rerun()
        return
    st.write(
        f"Исходно **{original_count:,}** строк; после удаления дубликатов по всем признакам "
        f"без целевой переменной — **{len(data):,}**. Пропуски заполнены медианами train из pickle."
        .replace(",", " ")
    )
    log_scale = st.checkbox("Логарифмическая шкала цены и пробега", value=True)
    st.caption("Логарифмическая шкала помогает видеть основную массу объектов при наличии выбросов. Все строки сохранены.")
    left, right = st.columns(2)
    with left:
        st.markdown("**Распределение стоимости**")
        fig, ax = plt.subplots(figsize=(6, 4))
        prices = data["selling_price"]
        bins = np.geomspace(prices.min(), prices.max(), 41) if log_scale else 40
        ax.hist(prices, bins=bins, color="#397A97", edgecolor="white", linewidth=0.4)
        if log_scale:
            ax.set_xscale("log")
        ax.set(xlabel="Стоимость, selling_price", ylabel="Количество автомобилей")
        display_figure(fig)
        st.caption("Длинный правый хвост: дорогих автомобилей существенно меньше, чем недорогих.")
    with right:
        st.markdown("**Распределение пробега**")
        fig, ax = plt.subplots(figsize=(6, 4))
        # symlog сохраняет автомобили с нулевым пробегом.
        bins = np.r_[0, np.geomspace(1, data["km_driven"].max(), 40)] if log_scale else 40
        ax.hist(data["km_driven"], bins=bins, color="#397A97", edgecolor="white", linewidth=0.4)
        if log_scale:
            ax.set_xscale("symlog", linthresh=1000)
            ax.set_xticks([0, 1000, 10_000, 100_000, 1_000_000],
                          ["0", "1 тыс.", "10 тыс.", "100 тыс.", "1 млн"])
        ax.set(xlabel="Пробег, км", ylabel="Количество автомобилей")
        display_figure(fig)
        st.caption("Встречаются очень большие пробеги; они растягивают обычную линейную шкалу.")
    for column, title, xlabel, explanation, container in [
        ("max_power", "Стоимость и мощность", "Мощность, bhp",
         "Более мощные автомобили в среднем дороже, но разброс цен остаётся большим.", left),
        ("year", "Стоимость и год выпуска", "Год выпуска",
         "У более новых автомобилей цена обычно выше. Одного года выпуска недостаточно для точной оценки.", right),
    ]:
        with container:
            st.markdown(f"**{title}**")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(data[column], prices, s=9, alpha=0.25, color="#397A97", rasterized=True)
            if log_scale:
                ax.set_yscale("log")
            ax.set(xlabel=xlabel, ylabel="Стоимость, selling_price")
            display_figure(fig)
            st.caption(explanation)
    with left:
        st.markdown("**Стоимость и коробка передач**")
        fig, ax = plt.subplots(figsize=(6, 4))
        categories = sorted(data["transmission"].unique())
        ax.boxplot(
            [data.loc[data["transmission"].eq(cat), "selling_price"] for cat in categories],
            tick_labels=[LABELS.get(cat, cat) for cat in categories],
            flierprops={"markersize": 2, "alpha": 0.25},
        )
        if log_scale:
            ax.set_yscale("log")
        ax.set_ylabel("Стоимость, selling_price")
        display_figure(fig)
        st.caption("У автомобилей с автоматом медиана цены выше. Это связь в данных, а не доказательство причинного влияния коробки.")
    with right:
        st.markdown("**Корреляции числовых признаков**")
        correlation = data.select_dtypes(include="number").corr(method="pearson")
        fig, ax = plt.subplots(figsize=(7, 5.5))
        heatmap = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(correlation)), correlation.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(correlation)), correlation.index, fontsize=8)
        for i in range(len(correlation)):
            for j in range(len(correlation)):
                value = correlation.iloc[i, j]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(value) > 0.6 else "black")
        fig.colorbar(heatmap, ax=ax, shrink=0.8)
        display_figure(fig)
        st.caption("Корреляция Пирсона рассчитана в исходном масштабе, независимо от переключателя. С ценой сильнее всего связана мощность; корреляция не означает причинность.")
    st.markdown(f"[Источник: cars_train.csv]({TRAIN_URL}). Кэш загрузки — 1 час.")


def model_tab(artifacts):
    st.subheader("Ridge-регрессия")
    st.write(
        "Линейная регрессия с L2-регуляризацией: штраф за большие коэффициенты "
        "помогает сдерживать переобучение. Категории закодированы One-Hot Encoding, "
        "затем все 23 признака стандартизируются внутри сохранённого Pipeline."
    )
    st.caption("Метрики ниже взяты из выполненного ноутбука, без нового обучения.")
    c1, c2, c3 = st.columns(3)
    c1.metric("alpha", f"{artifacts['model'].named_steps['ridge'].alpha:g}")
    c2.metric("CV R² · 10 фолдов", "0.6209")
    c3.metric("Test R²", "0.6029")
    st.dataframe(pd.DataFrame({
        "Выборка": ["Train", "Test"], "R²": [0.6578, 0.6029],
        "MSE": [98075817700.79811, 228290011513.38968],
    }), hide_index=True, width="stretch")
    st.metric("Бизнес-метрика на test", "26,9%")
    st.write(
        "Доля прогнозов, отличающихся от реальной стоимости не более чем на 10%: "
        "269 из 1000 автомобилей test. Относительная ошибка считается от реальной цены."
    )
    st.latex(r"\frac{1}{n}\sum_{i=1}^{n}\mathbf{1}\left[\frac{|\hat y_i-y_i|}{y_i}\leq 0.1\right]")
    st.markdown("**Коэффициенты сохранённой Ridge**")
    coefficients = pd.Series(
        artifacts["model"].named_steps["ridge"].coef_, index=artifacts["feature_names"]
    )
    coefficients = coefficients.loc[coefficients.abs().sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(9, 8))
    colors = np.where(coefficients >= 0, "#397A97", "#C66B4E")
    ax.barh(coefficients.index, coefficients.values, color=colors)
    ax.invert_yaxis()
    ax.axvline(0, color="#666666", linewidth=0.8)
    ax.set_xlabel("Коэффициент в единицах selling_price")
    ax.tick_params(axis="y", labelsize=9)
    display_figure(fig)
    st.caption("Сверху — наибольшие по модулю веса. Синий — положительный знак, терракотовый — отрицательный.")
    st.write(
        "Для числового признака коэффициент показывает изменение прогноза при увеличении "
        "признака на одно стандартное отклонение train при прочих равных. Это не эффект "
        "одного года или одной лошадиной силы. Для OHE-индикатора переход 0 → 1 даёт "
        "вклад coef / scale, поскольку индикаторы тоже стандартизированы. При смене "
        "категории меняются соответствующие индикаторы. Веса описывают модель и не "
        "доказывают причинность; редкие категории и связанные признаки усложняют интерпретацию."
    )
    with st.expander("Базовые категории, удалённые при OHE"):
        encoder = artifacts["encoder"]
        for col, categories, drop_index in zip(
            artifacts["cat_cols"], encoder.categories_, encoder.drop_idx_
        ):
            st.write(f"{col}: {categories[drop_index]}")


def main():
    st.set_page_config(page_title="Оценка стоимости автомобиля", page_icon="🚘", layout="wide")
    st.title("Стоимость подержанного автомобиля")
    st.caption("Домашнее задание № 1 · НИУ ВШЭ · Искусственный интеллект · Base")
    try:
        artifacts = load_artifacts()
    except Exception as exc:
        st.error("Не удалось загрузить model.pickle. Проверьте наличие файла и версии библиотек из requirements.txt.")
        st.caption(f"Причина: {exc}")
        st.stop()
    prediction, eda, info = st.tabs(["Предсказание стоимости", "Анализ данных (EDA)", "Информация о модели"])
    with prediction:
        prediction_tab(artifacts)
    with eda:
        eda_tab()
    with info:
        model_tab(artifacts)


if __name__ == "__main__":
    main()
