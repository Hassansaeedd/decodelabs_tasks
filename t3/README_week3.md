# 🎯 Project 3 — AI Recommendation Logic

> **DecodeLabs Industrial Training Kit | Batch 2026**
> **Week 3 | Artificial Intelligence Internship**

---

## 📌 Overview

This project implements a **Content-Based Filtering Recommendation Engine** — the same core technology powering Netflix, Spotify, Amazon, and LinkedIn. Given a user's skills as input, the system recommends the most relevant tech career paths using **TF-IDF vectorization** and **Cosine Similarity** scoring.

This marks a fundamental shift from Project 2's passive classification to **active prediction** — moving from "what is this data?" to "what does this user want?"

---

## 🎯 Objective

Build a Tech Stack Recommender that:
- Accepts a minimum of 3 user skills as input
- Matches preferences using TF-IDF + Cosine Similarity logic
- Outputs a ranked Top-N list of recommended job roles

---

## 🧰 Tech Stack

| Library | Purpose |
|---------|---------|
| Python 3.13 | Core language |
| Scikit-learn | TF-IDF Vectorizer, Cosine Similarity |
| Pandas | Dataset loading and management |
| NumPy | Vector mathematics |
| Matplotlib | Visualization dashboard |
| Seaborn | Heatmap visualizations |

---

## 📊 Dataset — raw_skills.csv

| Property | Value |
|----------|-------|
| Total Job Roles | 20 |
| Unique Skills | 80+ |
| Format | CSV (job_role, skills) |

**Sample roles included:**
Data Scientist, ML Engineer, DevOps Engineer, AI Engineer,
Full Stack Developer, Cybersecurity Analyst, Blockchain Developer,
NLP Engineer, Computer Vision Engineer, Robotics Engineer, and more.

---

## ⚙️ System Architecture — IPO Framework

```
INPUT                    PROCESS                    OUTPUT
──────────────────────────────────────────────────────────────
User Skills (3+)  →   TF-IDF Vectorization   →   Top-N Ranked
                  →   Cosine Similarity       →   Job Roles
                  →   Sort & Filter           →   Match Scores
```

### The 4-Step Ranking Pipeline

```
Step 1: INGESTION  → Capture user skills, build profile string
Step 2: SCORING    → Compute cosine similarity vs every job role
Step 3: SORTING    → Rank all roles by similarity score (desc)
Step 4: FILTERING  → Return only Top-N results (prevent overload)
```

---

## 🔑 Core Concepts

### TF-IDF Vectorization
Transforms text skills into weighted numerical vectors.
- **TF (Term Frequency)** — How often a skill appears in a role
- **IDF (Inverse Document Frequency)** — Penalizes skills common to many roles

```
Generic skills (python, git)  → LOW weight
Specific skills (solidity, ros) → HIGH weight
```

### Cosine Similarity
Measures the angle between two vectors — not their size.
```
Score = 1.0 → Perfect match (same direction)
Score = 0.0 → No match (perpendicular)
Score = -1  → Opposite interests
```

Why cosine over Euclidean? A user with 3 skills and one with 10 skills
can both point toward "Data Science". Cosine captures the direction of
interests, not the quantity of skills listed.

### Cold Start Handling
When a user enters skills not in our vocabulary:
```python
known = [s for s in user_skills if s in vectorizer.vocabulary_]
if len(known) == 0:
    # → Fallback to trending roles or onboarding survey
```

---

## 💻 Core Implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Build TF-IDF matrix from job role skill documents
vectorizer  = TfidfVectorizer(tokenizer=lambda x: x.split())
tfidf_matrix = vectorizer.fit_transform(df["skills"])

def recommend(user_skills, top_n=5):
    # Step 1: Ingestion
    user_profile = " ".join(user_skills)

    # Step 2: Scoring
    user_vector  = vectorizer.transform([user_profile])
    scores       = cosine_similarity(user_vector, tfidf_matrix)[0]

    # Step 3: Sorting
    sorted_idx   = np.argsort(scores)[::-1]

    # Step 4: Filtering
    return [(df.iloc[i]["job_role"], scores[i]) for i in sorted_idx[:top_n]]
```

---

## 📈 Sample Results

### User: Python + Machine Learning + Deep Learning + TensorFlow
| Rank | Job Role | Match Score |
|------|----------|-------------|
| 🥇 1 | ML Engineer | 89.3% |
| 🥈 2 | Data Scientist | 76.1% |
| 🥉 3 | AI Engineer | 71.4% |

### User: AWS + Docker + Kubernetes + Automation + Linux
| Rank | Job Role | Match Score |
|------|----------|-------------|
| 🥇 1 | DevOps Engineer | 94.2% |
| 🥈 2 | Cloud Architect | 81.7% |
| 🥉 3 | Systems Administrator | 52.3% |

---

## 🚀 How to Run

```bash
# Install dependencies
py -m pip install scikit-learn pandas numpy matplotlib seaborn

# Run the recommender
py tech_stack_recommender.py
```

**Output files generated:**
- `project3_recommender.png` — Full visualization dashboard

---

## 📁 Project Structure

```
project3/
│
├── tech_stack_recommender.py   # Main recommendation engine
├── raw_skills.csv              # Job roles & skills dataset
├── project3_recommender.png   # Output dashboard
└── README.md                  # This file
```

---

## 💡 Key Learnings

- **Content-Based vs Collaborative Filtering** — content-based works without historical user data, making it ideal for new systems
- **The Cold Start Problem** — every recommendation engine's biggest challenge and how to bypass it
- **Why Cosine over Euclidean** — direction matters more than magnitude in preference matching
- **TF-IDF is not just for NLP** — it works on any tag/label based dataset
- **This exact logic** powers Netflix, Spotify, Amazon, LinkedIn recommendations

---

## 🏢 About DecodeLabs

**DecodeLabs** | Greater Lucknow, India
🌐 [www.decodelabs.tech](http://www.decodelabs.tech) | 📧 decodelabs.tech@gmail.com

---

*"We do not write the rules. We provide history, and the machine derives the logic."*
*— DecodeLabs Project 3*
