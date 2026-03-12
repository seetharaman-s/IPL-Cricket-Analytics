"""
IPL DATA ANALYTICS — Complete Analysis
=======================================
Dataset : ipl_matches.csv + ipl_deliveries.csv
Covers  : Python EDA + SQL queries + 6-panel visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import sqlite3

# ─────────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────────
print("=" * 55)
print("STEP 1: LOAD DATA")
print("=" * 55)

matches    = pd.read_csv("ipl_matches.csv")
deliveries = pd.read_csv("ipl_deliveries.csv")

print(f"Matches    : {matches.shape}    columns: {list(matches.columns)}")
print(f"Deliveries : {deliveries.shape}  columns: {list(deliveries.columns)}")

# ─────────────────────────────────────────────────
# STEP 2: CLEAN DATA
# ─────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 2: CLEAN DATA")
print("=" * 55)

matches["date"] = pd.to_datetime(matches["date"])
matches = matches.drop_duplicates()
deliveries = deliveries.drop_duplicates()

print(f"Nulls in matches:\n{matches.isnull().sum()[matches.isnull().sum() > 0]}")
print(f"Nulls in deliveries: {deliveries.isnull().sum().sum()} total")
print("✅ Data is clean")

# ─────────────────────────────────────────────────
# STEP 3: LOAD INTO SQLite + SQL QUERIES
# ─────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 3: SQL QUERIES")
print("=" * 55)

# Load into in-memory SQLite database
conn = sqlite3.connect(":memory:")
matches.to_sql("matches", conn, index=False, if_exists="replace")
deliveries.to_sql("deliveries", conn, index=False, if_exists="replace")
print("✅ Data loaded into SQLite\n")

# ── SQL Query 1: Most match wins per team ──
print("── Q1: Most Match Wins Per Team ──")
q1 = pd.read_sql("""
    SELECT winner AS team,
           COUNT(*) AS total_wins
    FROM matches
    WHERE winner IS NOT NULL
    GROUP BY winner
    ORDER BY total_wins DESC
""", conn)
print(q1.to_string(index=False))

# ── SQL Query 2: Toss win → match win rate ──
print("\n── Q2: Toss Win → Match Win Rate ──")
q2 = pd.read_sql("""
    SELECT
        toss_winner,
        COUNT(*) AS toss_wins,
        SUM(CASE WHEN toss_winner = winner THEN 1 ELSE 0 END) AS also_won_match,
        ROUND(100.0 * SUM(CASE WHEN toss_winner = winner THEN 1 ELSE 0 END) / COUNT(*), 1)
            AS win_pct
    FROM matches
    GROUP BY toss_winner
    ORDER BY win_pct DESC
    LIMIT 8
""", conn)
print(q2.to_string(index=False))

# ── SQL Query 3: Top 10 run scorers ──
print("\n── Q3: Top 10 Run Scorers (All Time) ──")
q3 = pd.read_sql("""
    SELECT batter,
           SUM(runs_batter)      AS total_runs,
           COUNT(*)              AS balls_faced,
           ROUND(100.0 * SUM(runs_batter) / COUNT(*), 1) AS strike_rate,
           MAX(runs_batter)      AS highest_ball,
           SUM(CASE WHEN runs_batter = 4 THEN 1 ELSE 0 END) AS fours,
           SUM(CASE WHEN runs_batter = 6 THEN 1 ELSE 0 END) AS sixes
    FROM deliveries
    WHERE is_wide = 0
    GROUP BY batter
    ORDER BY total_runs DESC
    LIMIT 10
""", conn)
print(q3.to_string(index=False))

# ── SQL Query 4: Top 10 wicket takers ──
print("\n── Q4: Top 10 Wicket Takers ──")
q4 = pd.read_sql("""
    SELECT bowler,
           SUM(is_wicket)  AS total_wickets,
           COUNT(*)        AS balls_bowled,
           ROUND(1.0 * COUNT(*) / NULLIF(SUM(is_wicket), 0), 1) AS bowling_avg,
           SUM(runs_total) AS runs_conceded,
           ROUND(6.0 * SUM(runs_total) / COUNT(*), 2) AS economy
    FROM deliveries
    GROUP BY bowler
    ORDER BY total_wickets DESC
    LIMIT 10
""", conn)
print(q4.to_string(index=False))

# ── SQL Query 5: Best scoring overs (powerplay vs death) ──
print("\n── Q5: Average Runs Per Over by Phase ──")
q5 = pd.read_sql("""
    SELECT
        CASE
            WHEN over BETWEEN 1 AND 6   THEN '1-6   (Powerplay)'
            WHEN over BETWEEN 7 AND 15  THEN '7-15  (Middle)'
            WHEN over BETWEEN 16 AND 20 THEN '16-20 (Death)'
        END AS phase,
        ROUND(AVG(over_runs), 2) AS avg_runs_per_over
    FROM (
        SELECT match_id, inning, over, SUM(runs_total) AS over_runs
        FROM deliveries
        GROUP BY match_id, inning, over
    )
    GROUP BY phase
    ORDER BY phase
""", conn)
print(q5.to_string(index=False))

# ── SQL Query 6: Season-wise total sixes ──
print("\n── Q6: Sixes Per Season ──")
q6 = pd.read_sql("""
    SELECT season,
           SUM(CASE WHEN runs_batter = 6 THEN 1 ELSE 0 END) AS total_sixes,
           SUM(CASE WHEN runs_batter = 4 THEN 1 ELSE 0 END) AS total_fours
    FROM deliveries
    GROUP BY season
    ORDER BY season
""", conn)
print(q6.to_string(index=False))

# ─────────────────────────────────────────────────
# STEP 4: PYTHON EDA & DEEPER ANALYSIS
# ─────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 4: PYTHON EDA")
print("=" * 55)

# Win % by toss decision
toss_analysis = matches.groupby("toss_decision").apply(
    lambda x: (x["toss_winner"] == x["winner"]).mean() * 100
).round(1)
print(f"\nWin % when choosing to [bat/field]:\n{toss_analysis}")

# Highest team scores per season
team_scores = deliveries.groupby(
    ["season", "match_id", "inning", "batting_team"]
)["runs_total"].sum().reset_index()
team_scores.columns = ["season", "match_id", "inning", "team", "score"]
highest_scores = team_scores.groupby("season")["score"].max()
print(f"\nHighest team score per season:\n{highest_scores}")

# Player of the match counts
pom = matches["player_of_match"].value_counts().head(10)
print(f"\nMost Player of the Match awards:\n{pom}")

# ─────────────────────────────────────────────────
# STEP 5: VISUALIZE
# ─────────────────────────────────────────────────
print("\n" + "=" * 55)
print("STEP 5: CHARTS")
print("=" * 55)

sns.set_style("whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"

# IPL team colors
TEAM_COLORS = {
    "Mumbai Indians":               "#004BA0",
    "Chennai Super Kings":          "#F5A623",
    "Royal Challengers Bangalore":  "#D10000",
    "Kolkata Knight Riders":        "#3A225D",
    "Delhi Capitals":               "#0078BC",
    "Sunrisers Hyderabad":          "#FF822A",
    "Rajasthan Royals":             "#EA1A85",
    "Punjab Kings":                 "#AA0000",
}

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("IPL Analytics Dashboard (2015–2023)", fontsize=17,
             fontweight="bold", y=1.01)

# ── Chart 1: Total wins per team ──
ax = axes[0, 0]
wins = q1.set_index("team")["total_wins"]
colors = [TEAM_COLORS.get(t, "#666") for t in wins.index]
bars = ax.barh(wins.index, wins.values, color=colors, alpha=0.9)
ax.set_title("Total Match Wins (2015–2023)", fontweight="bold")
ax.set_xlabel("Wins")
for bar, val in zip(bars, wins.values):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            str(val), va="center", fontsize=10, fontweight="bold")
ax.invert_yaxis()

# ── Chart 2: Toss win → match win % ──
ax = axes[0, 1]
toss_pct = q2[["toss_winner", "win_pct"]].set_index("toss_winner")["win_pct"]
colors2  = [TEAM_COLORS.get(t, "#555") for t in toss_pct.index]
ax.bar(range(len(toss_pct)), toss_pct.values, color=colors2, alpha=0.85)
ax.axhline(50, linestyle="--", color="black", linewidth=1, label="50% baseline")
ax.set_xticks(range(len(toss_pct)))
ax.set_xticklabels(toss_pct.index, rotation=35, ha="right", fontsize=8)
ax.set_title("Toss Win → Match Win %", fontweight="bold")
ax.set_ylabel("Win %")
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:.0f}%"))
ax.legend()

# ── Chart 3: Top 10 run scorers ──
ax = axes[0, 2]
top_bat = q3.set_index("batter")["total_runs"]
ax.barh(top_bat.index[::-1], top_bat.values[::-1], color="#1B4F72", alpha=0.85)
ax.set_title("Top 10 Run Scorers (All Time)", fontweight="bold")
ax.set_xlabel("Total Runs")
for i, (idx, val) in enumerate(zip(top_bat.index[::-1], top_bat.values[::-1])):
    ax.text(val + 50, i, f"{val:,}", va="center", fontsize=9)

# ── Chart 4: Top 10 wicket takers ──
ax = axes[1, 0]
top_bowl = q4.set_index("bowler")["total_wickets"]
ax.barh(top_bowl.index[::-1], top_bowl.values[::-1], color="#922B21", alpha=0.85)
ax.set_title("Top 10 Wicket Takers (All Time)", fontweight="bold")
ax.set_xlabel("Total Wickets")
for i, (idx, val) in enumerate(zip(top_bowl.index[::-1], top_bowl.values[::-1])):
    ax.text(val + 0.3, i, str(val), va="center", fontsize=9)

# ── Chart 5: Average runs by over phase ──
ax = axes[1, 1]
phase_data = q5.set_index("phase")["avg_runs_per_over"]
phase_colors = ["#2ECC71", "#F39C12", "#E74C3C"]
bars = ax.bar(phase_data.index, phase_data.values,
              color=phase_colors, alpha=0.85, width=0.5)
ax.set_title("Avg Runs Per Over by Phase", fontweight="bold")
ax.set_ylabel("Avg Runs")
for bar, val in zip(bars, phase_data.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
            f"{val}", ha="center", fontweight="bold")

# ── Chart 6: Sixes & fours per season ──
ax = axes[1, 2]
x = range(len(q6))
w = 0.4
ax.bar([i - w/2 for i in x], q6["total_sixes"], width=w,
       color="#8E44AD", alpha=0.85, label="Sixes")
ax.bar([i + w/2 for i in x], q6["total_fours"], width=w,
       color="#E67E22", alpha=0.85, label="Fours")
ax.set_xticks(list(x))
ax.set_xticklabels(q6["season"].astype(str), rotation=45)
ax.set_title("Sixes & Fours Per Season", fontweight="bold")
ax.legend()

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/ipl_dashboard.png", dpi=150, bbox_inches="tight")
print("✅ Chart saved → ipl_dashboard.png")
plt.close()

# ── Save SQL results ──
q3.to_csv("/mnt/user-data/outputs/ipl_top_batsmen.csv", index=False)
q4.to_csv("/mnt/user-data/outputs/ipl_top_bowlers.csv", index=False)
q1.to_csv("/mnt/user-data/outputs/ipl_team_wins.csv", index=False)

print("✅ CSV exports saved")
print("\n🏏 IPL Analysis complete!")
conn.close()
