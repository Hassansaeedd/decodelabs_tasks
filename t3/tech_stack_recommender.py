"""
DecodeLabs - Artificial Intelligence Internship
Project 3: AI Recommendation Logic
Batch: 2026
Pipeline: User Skills → TF-IDF Vectorization → Cosine Similarity → Top-N Job Roles
"""

# ─────────────────────────────────────────────
# STEP 0: IMPORTS
# ─────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("=" * 65)
print("  DecodeLabs | Project 3: AI Recommendation Logic")
print("  Tech Stack Recommender — Content-Based Filtering Engine")
print("=" * 65)

# ─────────────────────────────────────────────
# STEP 1: LOAD THE DATASET (Ingestion Phase)
# ─────────────────────────────────────────────
print("\n📦 STEP 1: Loading Dataset")
print("-" * 45)

# Load raw_skills.csv from same folder as this script
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path   = os.path.join(script_dir, "raw_skills.csv")

df = pd.read_csv(csv_path)
print(f"  Total Job Roles  : {len(df)}")
print(f"  Columns          : {list(df.columns)}")
print(f"\n  Dataset Preview:")
print(df[["job_role"]].to_string(index=False))

# ─────────────────────────────────────────────
# STEP 2: TF-IDF VECTORIZATION
# ─────────────────────────────────────────────
print("\n⚙️  STEP 2: TF-IDF Vectorization")
print("-" * 45)

# Each job role's skills = one "document"
# TF-IDF will give higher weight to unique/specific skills
# and penalize common skills that appear in many roles
vectorizer = TfidfVectorizer(
    tokenizer=lambda x: x.split(),   # split on spaces (our CSV uses _ for multi-word)
    lowercase=True
)

# Fit and transform job role skill documents
tfidf_matrix = vectorizer.fit_transform(df["skills"])
feature_names = vectorizer.get_feature_names_out()

print(f"  Vocabulary Size  : {len(feature_names)} unique skills")
print(f"  Matrix Shape     : {tfidf_matrix.shape}  (roles × skills)")
print(f"\n  Sample skills in vocabulary:")
print(f"  {list(feature_names[:15])}")
print(f"\n  How TF-IDF works:")
print(f"  → Skills unique to few roles get HIGH weight (e.g. solidity, ros)")
print(f"  → Skills common to many roles get LOW weight (e.g. python, git)")

# ─────────────────────────────────────────────
# STEP 3: USER INPUT (minimum 3 skills)
# ─────────────────────────────────────────────
print("\n👤 STEP 3: User Profile Ingestion")
print("-" * 45)

# Define multiple test user profiles to demo the system
user_profiles = [
    {
        "name": "User A — ML Enthusiast",
        "skills": ["python", "machine_learning", "deep_learning", "tensorflow", "data_analysis"]
    },
    {
        "name": "User B — Cloud & DevOps",
        "skills": ["aws", "docker", "kubernetes", "automation", "linux"]
    },
    {
        "name": "User C — Web Developer",
        "skills": ["javascript", "react", "nodejs", "html", "css"]
    },
    {
        "name": "User D — Data & SQL",
        "skills": ["sql", "python", "pandas", "visualization", "statistics"]
    },
]

# ─────────────────────────────────────────────
# STEP 4: THE RECOMMENDATION ENGINE
# Core function — 4-step pipeline
# ─────────────────────────────────────────────
def recommend(user_skills, top_n=5, vectorizer=vectorizer,
              tfidf_matrix=tfidf_matrix, df=df):
    """
    4-Step Ranking Pipeline:
    1. Ingestion  — build user profile string from input skills
    2. Scoring    — compute cosine similarity vs every job role
    3. Sorting    — rank by similarity score descending
    4. Filtering  — return only top-N results
    """

    # ── Step 1: Ingestion ──────────────────────────────────────
    # Join user skills into a single string (same format as CSV)
    user_profile_str = " ".join([s.lower().replace(" ", "_")
                                  for s in user_skills])

    # ── Cold Start Guard ──────────────────────────────────────
    # Check if at least some skills are in the vocabulary
    known = [s for s in user_profile_str.split()
             if s in vectorizer.vocabulary_]
    if len(known) == 0:
        return None, user_profile_str, 0

    # ── Step 2: Scoring ───────────────────────────────────────
    # Transform user profile into TF-IDF vector using SAME vocabulary
    # (transform only — never fit on user input to prevent leakage)
    user_vector = vectorizer.transform([user_profile_str])

    # Calculate cosine similarity between user vector and ALL job roles
    similarity_scores = cosine_similarity(user_vector, tfidf_matrix)[0]

    # ── Step 3: Sorting ───────────────────────────────────────
    # Get indices sorted by similarity score (highest first)
    sorted_indices = np.argsort(similarity_scores)[::-1]

    # ── Step 4: Filtering ─────────────────────────────────────
    # Keep only top-N results with score > 0
    results = []
    for idx in sorted_indices[:top_n]:
        if similarity_scores[idx] > 0:
            results.append({
                "rank"        : len(results) + 1,
                "job_role"    : df.iloc[idx]["job_role"],
                "match_score" : round(similarity_scores[idx] * 100, 2),
                "skills"      : df.iloc[idx]["skills"]
            })

    return results, user_profile_str, len(known)


# ─────────────────────────────────────────────
# STEP 5: RUN RECOMMENDATIONS FOR ALL USERS
# ─────────────────────────────────────────────
print("\n🎯 STEP 4 & 5: Running Recommendations")
print("-" * 45)

all_results = {}

for user in user_profiles:
    results, profile_str, known_count = recommend(user["skills"], top_n=5)
    all_results[user["name"]] = results

    print(f"\n  👤 {user['name']}")
    print(f"  Skills entered : {user['skills']}")
    print(f"  Known in vocab : {known_count}/{len(user['skills'])} skills matched")
    print(f"  {'Rank':<6} {'Job Role':<30} {'Match Score':>12}")
    print(f"  {'-'*6} {'-'*30} {'-'*12}")

    if results:
        for r in results:
            bar = "█" * int(r["match_score"] / 5)
            print(f"  #{r['rank']:<5} {r['job_role']:<30} {r['match_score']:>8.1f}%  {bar}")
    else:
        print("  ⚠️  Cold Start: No matching skills found in vocabulary.")
        print("  💡  Suggestion: Try trending roles or onboarding survey.")

# ─────────────────────────────────────────────
# STEP 6: INTERACTIVE DEMO
# ─────────────────────────────────────────────
print("\n\n💬 STEP 6: Interactive Demo")
print("-" * 45)
print("  Simulating: User enters skills manually...")

custom_skills = ["python", "nlp", "transformers", "pytorch", "huggingface"]
custom_results, _, _ = recommend(custom_skills, top_n=3)

print(f"\n  Input Skills: {custom_skills}")
print(f"\n  🏆 Top 3 Recommended Roles:")
if custom_results:
    for r in custom_results:
        print(f"  {r['rank']}. {r['job_role']:<30} → {r['match_score']}% match")

# ─────────────────────────────────────────────
# STEP 7: VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n\n🎨 STEP 7: Generating Visualizations...")

fig = plt.figure(figsize=(22, 18), facecolor="#0d1117")
fig.suptitle(
    "DecodeLabs  |  Project 3: AI Recommendation Logic  |  Tech Stack Recommender",
    fontsize=15, color="white", fontweight="bold", y=0.98
)

DARK_BG  = "#0d1117"
PANEL_BG = "#161b22"
ORANGE   = "#e8623a"
BLUE     = "#1f6feb"
TEXT     = "#c9d1d9"
GRID     = "#30363d"
GREEN    = "#3fb950"
YELLOW   = "#d29922"
PURPLE   = "#8957e5"
TEAL     = "#39d353"

role_colors = [BLUE, ORANGE, GREEN, YELLOW, PURPLE]

# ── Plot 1–4: Top-5 Bar Charts for each user ──────────────────
positions = [1, 2, 3, 4]
for idx, (user_name, results) in enumerate(all_results.items()):
    ax = fig.add_subplot(4, 3, positions[idx] * 3 - 2)
    ax.set_facecolor(PANEL_BG)

    if results:
        roles  = [r["job_role"].replace(" ", "\n") for r in results]
        scores = [r["match_score"] for r in results]
        bars   = ax.barh(roles, scores,
                         color=[role_colors[i % len(role_colors)]
                                for i in range(len(scores))],
                         edgecolor=GRID, linewidth=0.5, height=0.6)
        for bar, score in zip(bars, scores):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    f"{score:.1f}%", va="center", ha="left",
                    color=TEXT, fontsize=8, fontweight="bold")
        ax.set_xlim(0, max(scores) * 1.25)

    short_name = user_name.split("—")[1].strip() if "—" in user_name else user_name
    ax.set_title(f"🎯 {short_name}", color=TEXT, fontsize=9, pad=6)
    ax.set_xlabel("Match Score (%)", color=TEXT, fontsize=7)
    ax.tick_params(colors=TEXT, labelsize=7)
    for spine in ax.spines.values(): spine.set_color(GRID)

# ── Plot 5: TF-IDF Heatmap (top skills × top roles) ──────────
ax5 = fig.add_subplot(4, 3, (2, 5))
ax5.set_facecolor(PANEL_BG)

# Select top 8 roles and top 12 most discriminating skills
top_roles_idx = list(range(8))
tfidf_dense   = tfidf_matrix[top_roles_idx, :].toarray()

# Get top 12 skills by variance (most discriminating)
variances     = np.var(tfidf_dense, axis=0)
top_skill_idx = np.argsort(variances)[::-1][:12]

heatmap_data = pd.DataFrame(
    tfidf_dense[:, top_skill_idx],
    index=[df.iloc[i]["job_role"] for i in top_roles_idx],
    columns=[feature_names[i] for i in top_skill_idx]
)

sns.heatmap(
    heatmap_data, annot=True, fmt=".2f", cmap="Blues",
    ax=ax5, linewidths=0.3, linecolor=GRID,
    annot_kws={"size": 7},
    cbar_kws={"shrink": 0.7}
)
ax5.set_title("TF-IDF Weight Matrix\n(Higher = More Unique/Specific to that Role)",
              color=TEXT, fontsize=9, pad=8)
ax5.tick_params(colors=TEXT, labelsize=7)
ax5.set_xlabel("Skills (unique → high weight)", color=TEXT, fontsize=8)
ax5.set_ylabel("Job Roles", color=TEXT, fontsize=8)

# ── Plot 6: Cosine Similarity Matrix (all roles vs all roles) ─
ax6 = fig.add_subplot(4, 3, (3, 6))
ax6.set_facecolor(PANEL_BG)

all_similarities = cosine_similarity(tfidf_matrix[:10], tfidf_matrix[:10])
role_labels_short = [df.iloc[i]["job_role"].replace(" ", "\n")
                     for i in range(10)]

sns.heatmap(
    all_similarities,
    xticklabels=role_labels_short,
    yticklabels=role_labels_short,
    annot=True, fmt=".2f", cmap="YlOrRd",
    ax=ax6, linewidths=0.3, linecolor=GRID,
    annot_kws={"size": 6},
    cbar_kws={"shrink": 0.7}
)
ax6.set_title("Role Similarity Matrix\n(How similar are job roles to each other?)",
              color=TEXT, fontsize=9, pad=8)
ax6.tick_params(colors=TEXT, labelsize=6, rotation=45)

# ── Plot 7: Vocabulary Size & Skill Frequency ─────────────────
ax7 = fig.add_subplot(4, 3, 10)
ax7.set_facecolor(PANEL_BG)

# Count how many roles each skill appears in
skill_freq = np.array((tfidf_matrix > 0).sum(axis=0)).flatten()
top_common_idx  = np.argsort(skill_freq)[::-1][:10]
top_common_skills = [feature_names[i] for i in top_common_idx]
top_common_freq   = [skill_freq[i] for i in top_common_idx]

bars = ax7.bar(top_common_skills, top_common_freq,
               color=ORANGE, edgecolor=GRID, linewidth=0.5)
for bar, val in zip(bars, top_common_freq):
    ax7.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
             str(val), ha="center", va="bottom", color=TEXT, fontsize=8)

ax7.set_title("Most Common Skills\n(Low IDF weight — generic)", color=TEXT, fontsize=9, pad=6)
ax7.set_ylabel("Roles containing skill", color=TEXT, fontsize=7)
ax7.tick_params(colors=TEXT, labelsize=7, rotation=45)
for spine in ax7.spines.values(): spine.set_color(GRID)

# ── Plot 8: Custom User Recommendation Donut ──────────────────
ax8 = fig.add_subplot(4, 3, 11)
ax8.set_facecolor(PANEL_BG)

if custom_results:
    labels = [r["job_role"] for r in custom_results]
    sizes  = [r["match_score"] for r in custom_results]
    colors_donut = [BLUE, ORANGE, GREEN]

    wedges, texts, autotexts = ax8.pie(
        sizes, labels=labels, colors=colors_donut,
        autopct="%1.1f%%", startangle=90,
        wedgeprops=dict(width=0.5, edgecolor=DARK_BG, linewidth=2),
        textprops=dict(color=TEXT, fontsize=7)
    )
    for at in autotexts:
        at.set_fontsize(7)
        at.set_color("white")
    ax8.set_title("NLP Engineer Skills\nTop 3 Role Match Distribution",
                  color=TEXT, fontsize=9, pad=8)

# ── Plot 9: Summary stats table ───────────────────────────────
ax9 = fig.add_subplot(4, 3, 12)
ax9.set_facecolor(PANEL_BG)
ax9.axis("off")

summary_rows = [
    ["Component", "Detail"],
    ["Algorithm", "Content-Based Filtering"],
    ["Vectorizer", "TF-IDF"],
    ["Similarity", "Cosine Similarity"],
    ["Dataset", f"{len(df)} Job Roles"],
    ["Vocabulary", f"{len(feature_names)} Unique Skills"],
    ["Input", "Min. 3 User Skills"],
    ["Output", "Top-N Ranked Roles"],
    ["Cold Start", "Handled ✓"],
    ["Pipeline Steps", "Ingest→Score→Sort→Filter"],
]

col_widths = [0.50, 0.48]
row_h      = 0.088
start_y    = 0.93

for r, row in enumerate(summary_rows):
    bg = BLUE if r == 0 else ("#21262d" if r % 2 == 0 else PANEL_BG)
    x  = 0.02
    for c, (cell, cw) in enumerate(zip(row, col_widths)):
        rect = plt.matplotlib.patches.FancyBboxPatch(
            (x, start_y - r * row_h - row_h),
            cw - 0.01, row_h - 0.005,
            boxstyle="round,pad=0.005",
            facecolor=bg, edgecolor=GRID, linewidth=0.5,
            transform=ax9.transAxes
        )
        ax9.add_patch(rect)
        color  = "white" if r == 0 else (GREEN if "✓" in str(cell) else TEXT)
        weight = "bold" if r == 0 else "normal"
        ax9.text(x + cw / 2 - 0.005,
                 start_y - r * row_h - row_h / 2,
                 cell, ha="center", va="center",
                 fontsize=7.5, color=color, fontweight=weight,
                 transform=ax9.transAxes)
        x += cw
ax9.set_title("System Summary", color=TEXT, fontsize=9, pad=8)

plt.tight_layout(rect=[0, 0, 1, 0.96])

save_path = os.path.join(script_dir, "project3_recommender.png")
plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
plt.close()
print(f"  Dashboard saved to: {save_path}")

# ─────────────────────────────────────────────
# STEP 8: FINAL SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 65)
print("  ✅ Project 3 Complete! System Summary:")
print(f"  DATASET  → {len(df)} job roles, {len(feature_names)} unique skills")
print("  PROCESS  → TF-IDF vectorization + Cosine Similarity")
print("  PIPELINE → Ingestion → Scoring → Sorting → Filtering")
print("  OUTPUT   → Personalised Top-N ranked career recommendations")
print("  COLD START handled → vocabulary check + fallback message")
print("=" * 65)
