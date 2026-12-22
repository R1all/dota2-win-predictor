#!/usr/bin/env python3
"""
app.py — День 5: Streamlit-дашборд «Dota 2 Win Predictor».

Разделы:
  Инсайты  — ключевые выводы проекта и готовые графики EDA
  Данные   — распределения с фильтрами по рангу и длительности
  Модели   — метрики, бейзлайны, абляции, коэффициенты логрега
  Draft Advisor — рекомендация героя для последнего пика (argmax P(win))

Запуск: streamlit run app.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from draft_advisor import ROLES, Advisor  # noqa: E402

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS_DIR = ROOT / "models"
FIGS = ROOT / "docs" / "figures"

st.set_page_config(page_title="Dota 2 Win Predictor", layout="wide", page_icon="🎯")


@st.cache_data
def load_raw() -> pd.DataFrame:
    return pd.read_csv(DATA / "raw_matches.csv", parse_dates=["start_time_utc"])


@st.cache_data
def load_heroes() -> pd.DataFrame:
    return pd.read_csv(DATA / "heroes.csv")


@st.cache_data
def load_matchups() -> pd.DataFrame:
    return pd.read_csv(DATA / "matchups.csv")


@st.cache_resource
def load_metrics() -> dict:
    return json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))


@st.cache_resource
def get_advisor() -> Advisor:
    return Advisor()


raw = load_raw()
heroes = load_heroes()
matchups = load_matchups()
name_of = dict(zip(heroes.hero_id, heroes.localized_name))
metrics = load_metrics()

page = st.sidebar.radio("Раздел", ("Инсайты", "Данные", "Модели", "Draft Advisor"),
                        key="page")


def pair_tables(df: pd.DataFrame, min_games: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Синергии (своя команда) и винрейты героев на подвыборке."""
    syn_games: Counter = Counter()
    syn_wins: Counter = Counter()
    hero_picks: Counter = Counter()
    hero_wins: Counter = Counter()
    for _, r in df.iterrows():
        rad = [int(x) for x in r.radiant_team.split(",")]
        dire = [int(x) for x in r.dire_team.split(",")]
        for i in range(5):
            hero_picks[rad[i]] += 1
            hero_picks[dire[i]] += 1
            hero_wins[rad[i]] += r.radiant_win
            hero_wins[dire[i]] += 1 - r.radiant_win
            for j in range(i + 1, 5):
                key = (min(rad[i], rad[j]), max(rad[i], rad[j]))
                syn_games[key] += 1
                syn_wins[key] += r.radiant_win
                key2 = (min(dire[i], dire[j]), max(dire[i], dire[j]))
                syn_games[key2] += 1
                syn_wins[key2] += 1 - r.radiant_win
    syn = pd.DataFrame([(a, b, g, syn_wins[(a, b)]) for (a, b), g in syn_games.items()],
                       columns=["hero_a", "hero_b", "games", "wins"])
    syn["label"] = [f"{name_of[a]} + {name_of[b]} (n={g})"
                    for a, b, g in zip(syn.hero_a, syn.hero_b, syn.games)]
    syn["wr"] = syn.wins / syn.games
    syn = syn[syn.games >= min_games].sort_values("wr", ascending=False)
    hr = pd.DataFrame({"hero_id": list(hero_picks.keys()),
                       "picks": list(hero_picks.values())})
    hr["wins"] = hr.hero_id.map(hero_wins)
    hr["wr"] = hr.wins / hr.picks
    hr["hero"] = hr.hero_id.map(name_of)
    return syn, hr.sort_values("wr", ascending=False)


# ============================== Инсайты ==============================
if page == "Инсайты":
    st.title("🎯 Dota 2 Win Predictor")
    st.caption("Прогноз исхода любительских матчей по драфту · OpenDota · "
               "20 015 ranked-матчей, снапшот 2026-12-20")

    c1, c2, c3 = st.columns(3)
    best_cv = metrics["baselines"]["quality_only"]["cv_accuracy_mean"]
    c1.metric("Матчей в выборке", "20 015")
    c2.metric("Винрейт Radiant", "50.0%")
    c3.metric("Лучшая модель (CV)", f"{best_cv:.3f}", "логрег, 6 фич")

    st.markdown("""
1. **Мета героев — главный сигнал.** Лучшей оказалась модель на 6 фичах
   (сглаженные винрейты составов в брекете): CV accuracy **0.568**. Добавление
   299 признаков (one-hot драфта, синергии, контр-пики, роли, про-приоры)
   точность не улучшило — структурные сигналы драфта в пабах на выборке
   20 тыс. матчей неотличимы от нуля.
2. **Стороны равны.** Радиант выигрывает ровно 50.0%; по медалям — U-кривая
   (Ancient 48.9%, Divine 52.7%), которая в среднем взаимно гасится. Ранг матча
   предсказать сторону не может (accuracy 0.498).
3. **Эффект новинки.** Свежий герой Bex & Bogg пикается в **38.4%** матчей —
   самый популярный герой сета; самый редкий — Lone Druid (0.9%).
4. **«Мифы vs данные».** Классические контр-пики не подтверждаются паб-агрегатами
   OpenDota: Spectre → Nature's Prophet — 5 побед из 15 матчей, Elder Titan →
   Meepo — 1 из 4. Матрица matchup'ов имеет медиану всего 37 матчей на пару.
5. **Синергии — игровые.** По нашей выборке: Wraith King + Ancient Apparition
   **70.2%** (124 матча), Shadow Shaman + Abaddon 67.6% — знакомые связки
   «контроль + добивание».
""")

    st.subheader("Графики")
    im1, im2, im3 = st.columns(3)
    im1.image(FIGS / "fig_02_radiant_winrate_by_medal.png",
              caption="Винрейт Radiant по медалям")
    im2.image(FIGS / "fig_07_synergy.png", caption="Топ синергий (наша выборка)")
    im3.image(FIGS / "fig_08_hero_winrate.png",
              caption="Винрейт героев с фильтром по играм")

# ============================== Данные ==============================
elif page == "Данные":
    st.title("📊 Данные и распределения")
    st.caption("Фильтры применяются ко всем графикам раздела")

    tiers = sorted(raw.avg_rank_tier.unique())
    r_lo, r_hi = st.slider("Диапазон avg_rank_tier",
                           int(min(tiers)), int(max(tiers)), (int(min(tiers)), int(max(tiers))),
                           key="rank_filter")
    d_lo, d_hi = st.slider("Длительность, мин", 15, 90, (15, 90), key="dur_filter")

    df = raw[(raw.avg_rank_tier.between(r_lo, r_hi))
             & (raw.duration.between(d_lo * 60, d_hi * 60))]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Матчей после фильтра", f"{len(df):,}")
    m2.metric("Винрейт Radiant", f"{df.radiant_win.mean():.1%}" if len(df) else "—")
    m3.metric("Медианная длительность",
              f"{df.duration.median()/60:.0f} мин" if len(df) else "—")
    m4.metric("Ранг: медиана", f"{df.avg_rank_tier.median():.0f}" if len(df) else "—")

    col1, col2 = st.columns(2)
    with col1:
        vc = df.avg_rank_tier.value_counts().sort_index()
        st.bar_chart(vc, height=280)
        st.caption("Распределение avg_rank_tier")
    with col2:
        dur = (df.duration // 60).value_counts().sort_index()
        st.bar_chart(dur, height=280)
        st.caption("Длительность, минут")

    if len(df) >= 200:
        syn, hr = pair_tables(df, min_games=100)
        col3, col4 = st.columns(2)
        with col3:
            picks = df.apply(lambda r: r.radiant_team.split(",") + r.dire_team.split(","),
                             axis=1).explode()
            pick_counts = picks.value_counts().head(15)
            pick_counts.index = [name_of.get(int(h), h) for h in pick_counts.index]
            st.bar_chart(pick_counts, height=360)
            st.caption("Топ-15 героев по частоте пика (на фильтре)")
        with col4:
            st.bar_chart(syn.set_index("label").head(10)["wr"], height=360)
            st.caption("Топ-10 синергий на фильтре (games ≥ 100)")
        hr_clean = hr[hr.picks >= 100].head(10).set_index("hero")["wr"]
        st.bar_chart(hr_clean, height=300)
        st.caption("Топ-10 винрейтов героев (пиков ≥ 100)")
    else:
        st.info("Слишком мало матчей после фильтра — ослабьте условия.")

# ============================== Модели ==============================
elif page == "Модели":
    st.title("🤖 Модели и метрики")
    st.caption("Стратифицированный 80/20 (seed 42), 5-fold CV; полный протокол — "
               "models/metrics.json")

    def flat(name: str, res: dict) -> dict:
        t = res.get("test", res)
        row = {"Модель": name, "Accuracy": t["accuracy"], "F1": t["f1"],
               "ROC-AUC": t["roc_auc"], "LogLoss": t["log_loss"]}
        if "cv_accuracy_mean" in res:
            row["CV acc"] = f"{res['cv_accuracy_mean']:.4f} ± {res['cv_accuracy_std']:.4f}"
        return row

    rows = [flat("Константный (50%)", metrics["baselines"]["constant"]),
            flat("Только ранг", metrics["baselines"]["rank_only"]),
            flat("Только качество героев ⭐", metrics["baselines"]["quality_only"]),
            flat(f"Логрег, все фичи (C={metrics.get('logreg_best_c')})",
                 metrics["models"]["logreg"]),
            flat("HistGradientBoosting", metrics["models"]["histgb"])]
    st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)

    st.bar_chart(pd.DataFrame(rows).set_index("Модель")["Accuracy"], height=300)
    st.caption(f"Лучший C логрега по CV: {metrics.get('logreg_best_c')} "
               f"(sweep в metrics.json)")

    st.subheader("Абляции (Δaccuracy к полной модели)")
    abl_rows = []
    for model_name, abl in metrics["ablations"].items():
        for key, res in abl.items():
            abl_rows.append({"Модель": model_name,
                             "Исключено": key.replace("no_", ""),
                             "Accuracy": res["test"]["accuracy"],
                             "Δ": res["delta_accuracy"]})
    st.dataframe(pd.DataFrame(abl_rows), width='stretch', hide_index=True)
    st.caption("Δ > 0 → группа признаков только мешает (шум); Δ < 0 → группа несёт сигнал.")

    st.subheader("Топ-15 коэффициентов логрега (фичи стандартизованы)")
    coefs = pd.DataFrame(metrics["logreg_top_coefficients"]).set_index("feature")
    st.bar_chart(coefs["coef"], height=360)

    st.subheader("Матрица ошибок на тестовой выборке")
    cm_data = metrics.get("confusion_matrix", {})
    if cm_data:
        cm_rows = []
        titles = {"tp_radiant_guessed": "Radiant победит — модель угадала",
                  "fn_radiant_missed": "Radiant победит — модель не угадала",
                  "fp_radiant_wrong": "Dire победит — модель не угадала",
                  "tn_dire_guessed": "Dire победит — модель угадала"}
        for key, title in titles.items():
            row = {"Исход": title}
            for model in ("logreg", "histgb"):
                row[model] = cm_data.get(model, {}).get(key)
            cm_rows.append(row)
        st.dataframe(pd.DataFrame(cm_rows), width='stretch', hide_index=True)
    cm_img = FIGS / "fig_09_confusion_matrix.png"
    if cm_img.exists():
        st.image(str(cm_img))
        st.caption("Строки — фактический исход, столбцы — прогноз модели. "
                   "Класс 1 = победа Radiant.")

    st.subheader("ROC-кривые на тесте")
    roc_img = FIGS / "fig_10_roc_curves.png"
    if roc_img.exists():
        st.image(str(roc_img))

# ============================== Draft Advisor ==============================
else:
    st.title("🧙 Draft Advisor")
    st.caption("Вы пикете последним: известны 4 союзника и 5 противника. "
               "Кандидаты ранжируются по P(победа) модели HistGradientBoosting. "
               "Качество рекомендаций ограничено точностью модели (~55–57%): "
               "советчик отражает мету и роли, «контр-пики» в пабах слабы (см. Инсайты).")

    advisor = get_advisor()
    hero_names = [name_of[h] for h in advisor.hero_ids]

    c1, c2 = st.columns(2)
    side = c1.radio("Ваша сторона", ("Radiant", "Dire"), key="adv_side",
                    horizontal=True)
    tier = c2.slider("Средний ранг лобби (avg_rank_tier)", 10, 80, 50, key="adv_tier")

    allies = st.multiselect("Союзники (4 героя)", hero_names, key="adv_allies")
    enemies = st.multiselect("Противники (5 героев)", hero_names, key="adv_enemies")
    role = st.selectbox("Ваша роль (фильтр кандидатов)", ("любая", *ROLES), key="adv_role")

    if st.button("Показать рекомендацию", key="adv_go", type="primary"):
        problems = []
        if len(allies) != 4:
            problems.append("выберите ровно 4 союзника")
        if len(enemies) != 5:
            problems.append("выберите ровно 5 противников")
        if set(allies) & set(enemies):
            problems.append("герои не должны повторяться")
        if problems:
            st.error("; ".join(problems))
        else:
            to_id = advisor.id_of
            with st.spinner("Считаю вероятности…"):
                res = advisor.recommend(
                    allies=[to_id[a] for a in allies],
                    enemies=[to_id[e] for e in enemies],
                    tier=tier, side=side.lower(),
                    role=None if role == "любая" else role)
            if len(res) == 0:
                st.warning("Нет кандидатов с такой ролью.")
            else:
                best = res.iloc[0]
                st.metric("Рекомендованный пик", best.hero,
                          f"P(победа) = {best.proba:.1%}")
                st.bar_chart(res.head(10).set_index("hero")["proba"], height=340)
                st.caption("Топ-10 кандидатов")
                st.dataframe(res, width='stretch', hide_index=True)
    else:
        st.info("Заполните составы и нажмите кнопку.")
