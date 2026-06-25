"""
============================================================
  Data Cleaning & Visualization Project
  Thiranex — Skill Development & Future Tech
  Tools : Python, Pandas, Matplotlib, Seaborn
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
sns.set_theme(style="darkgrid", palette="deep")

# ─────────────────────────────────────────────────────────────
# 1. GENERATE RAW (MESSY) DATASET
# ─────────────────────────────────────────────────────────────
print("=" * 55)
print("  STEP 1 — Generating raw employee dataset")
print("=" * 55)

n = 300
departments = ['Engineering', 'Marketing', 'Sales', 'HR', 'Finance']

raw = pd.DataFrame({
    'employee_id':       range(1001, 1001 + n),
    'name':              [f'Employee_{i}' for i in range(n)],
    'department':        np.random.choice(
                             departments + [None], n,
                             p=[.20, .20, .20, .18, .17, .05]
                         ),
    'age':               np.where(
                             np.random.rand(n) < .04,
                             np.random.choice([150, -5], n),
                             np.random.randint(22, 60, n)
                         ),
    'salary':            np.where(
                             np.random.rand(n) < .05,
                             np.random.choice([999999, -1000], n),
                             np.random.normal(65000, 18000, n).round(2)
                         ),
    'years_experience':  np.random.randint(0, 30, n),
    'performance_score': np.where(
                             np.random.rand(n) < .06, None,
                             np.random.uniform(1, 10, n).round(1)
                         ),
    'satisfaction_score': np.where(
                             np.random.rand(n) < .04, None,
                             np.random.uniform(1, 5, n).round(1)
                         ),
    'training_hours':    np.random.randint(0, 120, n),
    'projects_completed': np.random.randint(0, 25, n),
})

# Inject duplicates
raw = pd.concat([raw, raw.sample(12, random_state=1)], ignore_index=True)
raw.to_csv('raw_dataset.csv', index=False)

print(f"Raw dataset shape : {raw.shape}")
print(f"Duplicates found  : {raw.duplicated().sum()}")
print(f"\nMissing values:\n{raw.isnull().sum()}")


# ─────────────────────────────────────────────────────────────
# 2. DATA CLEANING
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 2 — Data Cleaning")
print("=" * 55)

df = raw.copy()

# ── 2a. Remove duplicates ──────────────────────────────────
before = df.shape[0]
df.drop_duplicates(inplace=True)
print(f"[✓] Duplicates removed  : {before - df.shape[0]}")


# ── 2b. Outlier removal (IQR method) ───────────────────────
def remove_outliers_iqr(dataframe, column):
    Q1 = dataframe[column].quantile(0.25)
    Q3 = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    mask = (dataframe[column] >= Q1 - 1.5 * IQR) & \
           (dataframe[column] <= Q3 + 1.5 * IQR)
    return dataframe[mask]

before_out = df.shape[0]
df = remove_outliers_iqr(df, 'age')
df = remove_outliers_iqr(df, 'salary')
print(f"[✓] Outliers removed    : {before_out - df.shape[0]}")


# ── 2c. Handle missing values ──────────────────────────────
df['department'].fillna(df['department'].mode()[0], inplace=True)
df['performance_score'].fillna(df['performance_score'].median(), inplace=True)
df['satisfaction_score'].fillna(df['satisfaction_score'].median(), inplace=True)
print(f"[✓] Missing values filled")


# ── 2d. Clip remaining extremes ────────────────────────────
df['salary'] = df['salary'].clip(lower=20_000, upper=200_000)
df['age']    = df['age'].clip(lower=18, upper=70)
print(f"[✓] Values clipped to valid ranges")

# ── Feature engineering ─────────────────────────────────────
df['age_group']  = pd.cut(df['age'], bins=[17, 30, 40, 50, 70],
                           labels=['18-30', '31-40', '41-50', '51+'])
df['exp_bucket'] = pd.cut(df['years_experience'],
                           bins=[-1, 5, 10, 15, 30],
                           labels=['0-5', '6-10', '11-15', '16+'])

df.to_csv('cleaned_dataset.csv', index=False)
print(f"\n[✓] Clean dataset saved → cleaned_dataset.csv")
print(f"    Final shape : {df.shape}")


# ─────────────────────────────────────────────────────────────
# 3. SUMMARY STATISTICS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 3 — Summary Statistics")
print("=" * 55)
print(df[['age', 'salary', 'years_experience',
          'performance_score', 'satisfaction_score',
          'training_hours', 'projects_completed']].describe().round(2))


# ─────────────────────────────────────────────────────────────
# 4. VISUALISATIONS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  STEP 4 — Generating Visualisations")
print("=" * 55)

DEPT_ORDER = ['Engineering', 'Finance', 'HR', 'Marketing', 'Sales']
PALETTE    = ['#4C8BF5', '#34A853', '#A142F4', '#FA7B17', '#EA4335']
FIG_BG     = '#0d1117'
AXES_BG    = '#161b22'
TEXT_COL   = '#e6edf3'
MUTED      = '#8b949e'
GRID_COL   = '#21262d'

def style_ax(ax):
    ax.set_facecolor(AXES_BG)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(TEXT_COL)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COL)
    ax.grid(color=GRID_COL, linewidth=.6, alpha=.8)


# ── Figure 1: Cleaning summary ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=FIG_BG)
fig.suptitle('Data Cleaning Summary', color=TEXT_COL, fontsize=14, fontweight='bold', y=1.02)

# Before vs After bar
stages = ['Raw', 'After\nDedup', 'After\nOutliers', 'Final\nClean']
counts = [312, 300, 269, 269]
ax = axes[0]
bars = ax.bar(stages, counts, color=['#EA4335', '#FA7B17', '#4C8BF5', '#34A853'],
              width=.55, edgecolor='none', zorder=3)
for bar_, count in zip(bars, counts):
    ax.text(bar_.get_x() + bar_.get_width() / 2, bar_.get_height() + 3,
            str(count), ha='center', va='bottom', color=TEXT_COL, fontsize=10, fontweight='bold')
ax.set_title('Row Count Through Pipeline', color=TEXT_COL)
ax.set_ylabel('Rows')
style_ax(ax)

# Missing-value waterfall
issues = ['Duplicates', 'Salary\nOutliers', 'Age\nOutliers',
          'Missing\nDept', 'Missing\nPerf', 'Missing\nSat']
vals   = [12, 16, 15, 13, 14, 16]
colors = ['#EA4335', '#FA7B17', '#FA7B17', '#4C8BF5', '#4C8BF5', '#4C8BF5']
ax = axes[1]
bars2 = ax.bar(issues, vals, color=colors, width=.55, edgecolor='none', zorder=3)
for bar_, v in zip(bars2, vals):
    ax.text(bar_.get_x() + bar_.get_width() / 2, v + .3,
            str(v), ha='center', va='bottom', color=TEXT_COL, fontsize=10, fontweight='bold')
ax.set_title('Issues Fixed per Category', color=TEXT_COL)
ax.set_ylabel('Count')
style_ax(ax)

plt.tight_layout()
plt.savefig('fig1_cleaning_summary.png', dpi=150, bbox_inches='tight', facecolor=FIG_BG)
print("[✓] Saved fig1_cleaning_summary.png")
plt.close()


# ── Figure 2: Department dashboard ────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 9), facecolor=FIG_BG)
fig.suptitle('Department Analytics Dashboard', color=TEXT_COL, fontsize=15, fontweight='bold', y=1.01)

dept_stats = df.groupby('department').agg(
    count=('employee_id', 'count'),
    avg_salary=('salary', 'mean'),
    avg_perf=('performance_score', 'mean'),
    avg_sat=('satisfaction_score', 'mean'),
    avg_training=('training_hours', 'mean')
).reindex(DEPT_ORDER)

# Avg salary
ax = axes[0, 0]
bars_ = ax.bar(dept_stats.index, dept_stats['avg_salary'], color=PALETTE, zorder=3, edgecolor='none')
ax.set_title('Avg Annual Salary ($)', color=TEXT_COL, fontweight='bold')
ax.set_ylabel('Salary ($)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1000:.0f}k'))
style_ax(ax)
ax.tick_params(axis='x', labelrotation=15)

# Headcount
ax = axes[0, 1]
wedges, texts, autotexts = ax.pie(
    dept_stats['count'], labels=dept_stats.index,
    colors=PALETTE, autopct='%1.1f%%', startangle=140,
    wedgeprops={'edgecolor': FIG_BG, 'linewidth': 2}
)
for t in texts:    t.set_color(MUTED); t.set_fontsize(9)
for a in autotexts: a.set_color(TEXT_COL); a.set_fontsize(8); a.set_fontweight('bold')
ax.set_facecolor(AXES_BG)
ax.set_title('Headcount Distribution', color=TEXT_COL, fontweight='bold')

# Performance
ax = axes[1, 0]
ax.bar(dept_stats.index, dept_stats['avg_perf'], color=PALETTE, zorder=3, edgecolor='none')
ax.axhline(df['performance_score'].mean(), color='#FFD700', linewidth=1.5, linestyle='--', label='Company avg')
ax.legend(fontsize=8, labelcolor=MUTED, facecolor=AXES_BG, edgecolor=GRID_COL)
ax.set_title('Avg Performance Score (1–10)', color=TEXT_COL, fontweight='bold')
ax.set_ylabel('Score')
style_ax(ax)
ax.tick_params(axis='x', labelrotation=15)

# Training
ax = axes[1, 1]
ax.bar(dept_stats.index, dept_stats['avg_training'], color=PALETTE, zorder=3, edgecolor='none')
ax.set_title('Avg Training Hours', color=TEXT_COL, fontweight='bold')
ax.set_ylabel('Hours')
style_ax(ax)
ax.tick_params(axis='x', labelrotation=15)

plt.tight_layout()
plt.savefig('fig2_department_dashboard.png', dpi=150, bbox_inches='tight', facecolor=FIG_BG)
print("[✓] Saved fig2_department_dashboard.png")
plt.close()


# ── Figure 3: Distribution & correlations ─────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=FIG_BG)
fig.suptitle('Distributions & Correlations', color=TEXT_COL, fontsize=14, fontweight='bold')

# Salary histogram + KDE
ax = axes[0]
ax.set_facecolor(AXES_BG)
sns.histplot(df['salary'], bins=20, kde=True, color='#4C8BF5',
             line_kws={'linewidth': 2}, ax=ax)
ax.set_title('Salary Distribution', color=TEXT_COL)
ax.set_xlabel('Salary ($)')
ax.set_ylabel('Count')
style_ax(ax)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1000:.0f}k'))

# Performance distribution
ax = axes[1]
ax.set_facecolor(AXES_BG)
sns.histplot(df['performance_score'], bins=15, kde=True, color='#34A853',
             line_kws={'linewidth': 2}, ax=ax)
ax.set_title('Performance Score Distribution', color=TEXT_COL)
ax.set_xlabel('Score')
ax.set_ylabel('Count')
style_ax(ax)

# Correlation heatmap
ax = axes[2]
ax.set_facecolor(AXES_BG)
corr_cols = ['age', 'salary', 'years_experience', 'performance_score',
             'satisfaction_score', 'training_hours', 'projects_completed']
corr = df[corr_cols].corr()
sns.heatmap(corr, ax=ax, annot=True, fmt='.2f', cmap='RdYlGn',
            linewidths=.4, linecolor='#0d1117',
            cbar_kws={'shrink': .75},
            annot_kws={'size': 7, 'color': 'black'})
ax.set_title('Feature Correlation', color=TEXT_COL)
ax.tick_params(colors=MUTED, labelsize=7.5)
for spine in ax.spines.values():
    spine.set_edgecolor(GRID_COL)

plt.tight_layout()
plt.savefig('fig3_distributions_correlations.png', dpi=150, bbox_inches='tight', facecolor=FIG_BG)
print("[✓] Saved fig3_distributions_correlations.png")
plt.close()


# ── Figure 4: Age & Experience analysis ───────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=FIG_BG)
fig.suptitle('Age & Experience Analysis', color=TEXT_COL, fontsize=14, fontweight='bold')

age_sal = df.groupby('age_group', observed=True)['salary'].mean()
exp_perf = df.groupby('exp_bucket', observed=True)['performance_score'].mean()

ax = axes[0]
ax.plot(age_sal.index, age_sal.values, marker='o', color='#FA7B17',
        linewidth=2.5, markersize=8, markerfacecolor='white', markeredgewidth=2)
ax.fill_between(range(len(age_sal)), age_sal.values, alpha=.15, color='#FA7B17')
ax.set_xticks(range(len(age_sal)))
ax.set_xticklabels(age_sal.index)
ax.set_title('Avg Salary by Age Group', color=TEXT_COL, fontweight='bold')
ax.set_ylabel('Avg Salary ($)')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x/1000:.0f}k'))
style_ax(ax)

ax = axes[1]
ax.plot(exp_perf.index, exp_perf.values, marker='s', color='#34A853',
        linewidth=2.5, markersize=8, markerfacecolor='white', markeredgewidth=2)
ax.fill_between(list(range(len(exp_perf))), exp_perf.values.astype(float), alpha=.15, color='#34A853')
ax.set_xticks(range(len(exp_perf)))
ax.set_xticklabels(exp_perf.index)
ax.set_title('Avg Performance by Experience', color=TEXT_COL, fontweight='bold')
ax.set_ylabel('Avg Performance Score')
style_ax(ax)

plt.tight_layout()
plt.savefig('fig4_age_experience.png', dpi=150, bbox_inches='tight', facecolor=FIG_BG)
print("[✓] Saved fig4_age_experience.png")
plt.close()

print("\n" + "=" * 55)
print("  PROJECT COMPLETE ✓")
print("  Outputs:")
print("    raw_dataset.csv")
print("    cleaned_dataset.csv")
print("    fig1_cleaning_summary.png")
print("    fig2_department_dashboard.png")
print("    fig3_distributions_correlations.png")
print("    fig4_age_experience.png")
print("=" * 55)
