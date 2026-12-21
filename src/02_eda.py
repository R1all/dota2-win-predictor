#!/usr/bin/env python3
"""
02_eda.py — День 2: контроль качества данных и разведочный анализ (EDA).

Читает data/raw_matches.csv, data/heroes.csv, data/matchups.csv:
  - печатает отчёт о качестве (дубликаты, пропуски, константы фильтров, покрытие);
  - сохраняет графики в docs/figures/;
  - печатает контрольные числа (основа для docs/eda_summary.md).

Запуск: python src/02_eda.py
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # рендер без окна (macOS/CI)
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGS = ROOT / "docs" / "figures"

# avg_rank_tier кратен 10 у «круглых» медалей: 10..19 = Herald, …, 80 = Immortal
MEDALS = {10: "Herald", 20: "Guardian", 30: "Crusader", 40: "Archon",
          50: "Legend", 60: "Ancient", 70: "Divine", 80: "Immortal"}


def log(section: str) -> None:
    print(f"\n=== {section} ===")


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=150)
    plt.close(fig)
    print(f"  график: docs/figures/{name}")


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    raw = pd.read_csv(DATA / "raw_matches.csv", parse_dates=["start_time_utc"])
    heroes = pd.read_csv(DATA / "heroes.csv")
    matchups = pd.read_csv(DATA / "matchups.csv")
    for col in ("games_played", "wins"):  # приходят как float из CSV
        matchups[col] = matchups[col].astype(int)
    name_of = dict(zip(heroes["hero_id"], heroes["localized_name"]))

    # ---------- 1. Качество данных ----------
    log("1. Качество данных")
    print(f"raw_matches: {len(raw)} строк | heroes: {len(heroes)} | matchups: {len(matchups)}")
    print(f"дубликаты match_id: {raw['match_id'].duplicated().sum()}")
    print(f"пропуски: {raw.isna().sum().sum()} всего "
          f"({raw.isna().sum()[raw.isna().sum() > 0].to_dict() or 'нет по колонкам'})")
    print(f"game_mode: {sorted(raw['game_mode'].unique())} | "
          f"lobby_type: {sorted(raw['lobby_type'].unique())}")
    span = raw["start_time_utc"]
    print(f"период сбора: {span.min()} .. {span.max()} "
          f"({(span.max() - span.min()).total_seconds() / 3600:.1f} ч)")

    # ---------- 2. Пики героев и покрытие ----------
    log("2. Пики героев и покрытие справочника")
    picks: Counter[int] = Counter()
    for col in ("radiant_team", "dire_team"):
        for s in raw[col]:
            picks.update(int(h) for h in s.split(","))
    unknown = sorted(set(picks) - set(heroes["hero_id"]))
    never_picked = sorted(set(heroes["hero_id"]) - set(picks))
    print(f"уникальных героев в матчах: {len(picks)} из {len(heroes)} в справочнике")
    print(f"нет в справочнике: {unknown or 'нет'} | не встретились: {never_picked or 'нет'}")
    pick_df = (pd.DataFrame(sorted(picks.items()), columns=["hero_id", "picks"])
               .assign(rate_pct=lambda d: 100 * d["picks"] / len(raw),
                       hero=lambda d: d["hero_id"].map(name_of))
               .sort_values("picks", ascending=False))
    print(f"самый популярный: {pick_df.iloc[0]['hero']} ({pick_df.iloc[0]['rate_pct']:.1f}% матчей) | "
          f"самый редкий: {pick_df.iloc[-1]['hero']} ({pick_df.iloc[-1]['rate_pct']:.1f}%)")

    # ---------- 3. Целевая переменная и ранги ----------
    log("3. Целевая переменная (radiant_win) и ранги")
    print(f"винрейт Radiant: {raw['radiant_win'].mean():.3f}")
    raw["medal"] = (raw["avg_rank_tier"] // 10) * 10
    by_medal = raw.groupby("medal")["radiant_win"].agg(["mean", "size"]).rename(
        columns={"mean": "winrate", "size": "matches"})
    print(by_medal.assign(winrate=lambda d: (100 * d["winrate"]).round(1)).to_string())
    print(f"avg_rank_tier: медиана {raw['avg_rank_tier'].median():.0f}, "
          f"интерквартильный размах {raw['avg_rank_tier'].quantile(.25):.0f}.."
          f"{raw['avg_rank_tier'].quantile(.75):.0f}")

    dur_min = raw["duration"] / 60
    log("4. Длительность матчей (минуты)")
    print(f"мин {dur_min.min():.0f} | медиана {dur_min.median():.0f} | "
          f"среднее {dur_min.mean():.0f} | p95 {dur_min.quantile(.95):.0f}")

    # ---------- 5. Матчапы ----------
    log("5. Матрица контр-пиков (matchups)")
    print(f"дубликаты пар: {matchups.duplicated(['hero_a', 'hero_b']).sum()} | "
          f"нулевых games_played: {(matchups['games_played'] == 0).sum()}")
    print(f"колонка advantage: min {matchups['advantage'].min():.0f} .. "
          f"max {matchups['advantage'].max():.0f} (шкала OpenDota, стандартизируем на шаге признаков)")
    m = matchups.copy()
    m["h2h_winrate"] = m["wins"] / m["games_played"]  # наш собственный h2h-винрейт
    # симметрия: перевес A против B должен быть зеркален перевесу B против A
    joined = m.merge(m, left_on=["hero_a", "hero_b"], right_on=["hero_b", "hero_a"],
                     suffixes=("_ab", "_ba"))
    sym = (joined["h2h_winrate_ab"] + joined["h2h_winrate_ba"] - 1).abs()
    print(f"пар с данными в обе стороны: {len(joined)} | "
          f"медианное |зеркальное отклонение|: {sym.median():.4f}")
    print(f"h2h-винрейт: min {m['h2h_winrate'].min():.3f} .. max {m['h2h_winrate'].max():.3f}")
    for thr in (1000, 200):
        top = (m[m["games_played"] >= thr]
               .sort_values("h2h_winrate", ascending=False).head(12))
        if len(top) >= 12:
            break
    print(f"топ контр-пиков (games_played >= {thr}):")
    for _, row in top.iterrows():
        print(f"  {name_of[row['hero_a']]} против {name_of[row['hero_b']]}: "
              f"{row['h2h_winrate']:.1%} ({int(row['games_played'])} матчей)")

    # ---------- 6. Синергии и винрейты героев на нашей выборке ----------
    log("6. Синергии и винрейты героев (наша выборка)")
    syn_games: Counter = Counter()
    syn_wins: Counter = Counter()
    hero_picks: Counter = Counter()
    hero_wins: Counter = Counter()
    for _, r in raw.iterrows():
        rad = [int(x) for x in r.radiant_team.split(",")]
        dire = [int(x) for x in r.dire_team.split(",")]
        for i in range(5):
            hero_picks[rad[i]] += 1
            hero_picks[dire[i]] += 1
            hero_wins[rad[i]] += r.radiant_win
            hero_wins[dire[i]] += 1 - r.radiant_win
            for j in range(i + 1, 5):
                key_r = (min(rad[i], rad[j]), max(rad[i], rad[j]))
                syn_games[key_r] += 1
                syn_wins[key_r] += r.radiant_win
                key_d = (min(dire[i], dire[j]), max(dire[i], dire[j]))
                syn_games[key_d] += 1
                syn_wins[key_d] += 1 - r.radiant_win
    syn_df = pd.DataFrame(
        [(a, b, g, syn_wins[(a, b)]) for (a, b), g in syn_games.items()],
        columns=["hero_a", "hero_b", "games", "wins"])
    syn_df["wr"] = syn_df["wins"] / syn_df["games"]
    syn_thr = next((t for t in (100, 50, 25) if (syn_df.games >= t).sum() >= 12), 0)
    top_syn = (syn_df[syn_df.games >= syn_thr]
               .sort_values("wr", ascending=False).head(12))
    print(f"синергий-пар: {len(syn_df)} | порог для топа: games >= {syn_thr}")
    for _, row in top_syn.iterrows():
        print(f"  {name_of[row['hero_a']]} + {name_of[row['hero_b']]}: {row['wr']:.1%} "
              f"({int(row['games'])} матчей в одной команде)")

    hero_df = pd.DataFrame(sorted(hero_picks.items()), columns=["hero_id", "picks"])
    hero_df["wins"] = hero_df["hero_id"].map(hero_wins)
    hero_df["wr"] = hero_df["wins"] / hero_df["picks"]
    hero_df["hero"] = hero_df["hero_id"].map(name_of)
    PICK_FILTER = 500
    kept = hero_df[hero_df.picks >= PICK_FILTER]
    print(f"героев с >= {PICK_FILTER} пиков: {len(kept)} из {len(hero_df)} "
          f"(отфильтровано {len(hero_df) - len(kept)})")
    print("топ-5 винрейтов с фильтром:")
    for _, row in kept.sort_values("wr", ascending=False).head(5).iterrows():
        print(f"  {row['hero']}: {row['wr']:.1%} (n={int(row['picks'])})")

    # ---------- Графики ----------
    log("Графики -> docs/figures/")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    # корзина шириной 1: avg_rank_tier целочисленный и с пропусками,
    # корзина шириной 2 давала чередование высоких/низких столбцов
    sns.histplot(raw["avg_rank_tier"], bins=range(10, 82), ax=ax, color="#4c72b0")
    ax.set_title("Распределение среднего ранга матча")
    ax.set_xlabel("avg_rank_tier (10 = Herald … 80 = Immortal)")
    ax.set_ylabel("Матчей")
    save(fig, "fig_01_rank_distribution.png")

    labels = [f"{MEDALS.get(int(med), med)}\n(n={int(row['matches'])})"
              for med, row in by_medal.iterrows()]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(labels, 100 * by_medal["winrate"], color="#55a868")
    ax.axhline(50, color="crimson", linestyle="--", linewidth=1, label="50%")
    for i, wr in enumerate(by_medal["winrate"]):
        ax.text(i, 100 * wr + 0.15, f"{100 * wr:.1f}", ha="center", fontsize=8)
    ax.set_title("Винрейт Radiant по ранговым брекетам")
    ax.set_ylabel("Доля побед Radiant, %")
    ax.set_ylim(44, 56)
    ax.legend()
    ax.tick_params(axis="x", labelsize=8)
    save(fig, "fig_02_radiant_winrate_by_medal.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(dur_min, bins=range(15, 85), ax=ax, color="#c44e52")
    ax.axvline(dur_min.median(), color="black", linestyle="--", linewidth=1,
               label=f"медиана {dur_min.median():.0f} мин")
    ax.set_title("Длительность матчей")
    ax.set_xlabel("Минут")
    ax.set_ylabel("Матчей")
    ax.legend()
    save(fig, "fig_03_duration.png")

    per_5min = raw.set_index("start_time_utc").resample("5min").size()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(per_5min.index, per_5min.values, color="#4c72b0")
    ax.set_title("Матчей в 5-минутных интервалах (окно сбора)")
    ax.set_ylabel("Матчей")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(axis="x", rotation=30)
    save(fig, "fig_04_matches_per_hour.png")

    top20 = pick_df.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top20["hero"], top20["rate_pct"], color="#8172b3")
    ax.set_title("Топ-20 героев по частоте пика")
    ax.set_xlabel("Доля матчей с героем, %")
    save(fig, "fig_05_top_picked_heroes.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.histplot(m["h2h_winrate"], bins=40, ax=axes[0], color="#4c72b0")
    axes[0].axvline(0.5, color="crimson", linestyle="--", linewidth=1)
    axes[0].set_title("Винрейт пары героев (head-to-head)")
    axes[0].set_xlabel("Доля побед hero_a против hero_b")
    axes[0].set_ylabel("Пар")
    top_plot = top.iloc[::-1]
    axes[1].barh([f"{name_of[a]}\nvs {name_of[b]}" for a, b in
                  zip(top_plot["hero_a"], top_plot["hero_b"])],
                 100 * top_plot["h2h_winrate"], color="#c44e52")
    axes[1].axvline(50, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlim(45, 66)  # ось от 0 сжимает разницу баров 58-63% в одну линию
    axes[1].set_title(f"Топ-12 контр-пиков (games_played >= {thr})")
    axes[1].set_xlabel("h2h-винрейт, %")
    axes[1].tick_params(axis="y", labelsize=7)
    save(fig, "fig_06_matchups.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    top_syn_plot = top_syn.iloc[::-1]
    ax.barh([f"{name_of[a]} + {name_of[b]}\n(n={int(g)})"
             for a, b, g in zip(top_syn_plot["hero_a"], top_syn_plot["hero_b"],
                                top_syn_plot["games"])],
            100 * top_syn_plot["wr"], color="#55a868")
    ax.axvline(50, color="black", linestyle="--", linewidth=1)
    ax.set_xlim(40, 70)
    ax.set_title(f"Топ-12 синергий в одной команде (games >= {syn_thr}, наша выборка)")
    ax.set_xlabel("Винрейт команды с парой, %")
    ax.tick_params(axis="y", labelsize=7)
    save(fig, "fig_07_synergy.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].scatter(hero_df["picks"], 100 * hero_df["wr"], s=18, alpha=0.6, color="#4c72b0")
    axes[0].axhline(50, color="crimson", linestyle="--", linewidth=1)
    axes[0].axvline(PICK_FILTER, color="black", linestyle=":", linewidth=1)
    axes[0].set_xscale("log")
    axes[0].set_title("Винрейт героя в выборке vs число пиков")
    axes[0].set_xlabel("Пиков (log)")
    axes[0].set_ylabel("Винрейт, %")
    hero_top = kept.sort_values("wr", ascending=False).head(12).iloc[::-1]
    axes[1].barh([f"{row['hero']} (n={int(row['picks'])})" for _, row in hero_top.iterrows()],
                 100 * hero_top["wr"], color="#8172b3")
    axes[1].axvline(50, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlim(40, 62)
    axes[1].set_title(f"Топ-12 винрейтов героев (фильтр: пиков >= {PICK_FILTER})")
    axes[1].set_xlabel("Винрейт, %")
    axes[1].tick_params(axis="y", labelsize=7)
    save(fig, "fig_08_hero_winrate.png")

    log("Готово")
    print(f"Период: {span.min():%Y-%m-%d %H:%M} .. {span.max():%Y-%m-%d %H:%M} UTC | "
          f"матчей {len(raw)} | героев {len(picks)} | винрейт Radiant "
          f"{raw['radiant_win'].mean():.1%}")


if __name__ == "__main__":
    main()
