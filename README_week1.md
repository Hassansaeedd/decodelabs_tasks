# 🛠️ Project 1 — AI Development Environment Setup

> **DecodeLabs Industrial Training Kit | Batch 2026**
> **Week 1 | Artificial Intelligence Internship**

---

## 📌 Overview

This project marks the foundation of my AI/ML engineering journey at DecodeLabs. Before building any intelligent system, every professional AI engineer must first construct a reliable, reproducible development environment. This milestone covers the complete setup of a Python-based AI/ML workspace — from installing Python to running the first successful ML import.

---

## 🎯 Objective

Set up a fully functional Python development environment capable of supporting Artificial Intelligence and Machine Learning projects, including all core scientific computing and data science libraries.

---

## 🧰 Tools & Technologies Installed

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.13+ | Core programming language |
| pip | Latest | Package manager |
| NumPy | Latest | Numerical computing & arrays |
| Pandas | Latest | Data manipulation & analysis |
| Matplotlib | Latest | Data visualization |
| Seaborn | Latest | Statistical visualization |
| Scikit-learn | Latest | Machine learning algorithms |
| Jupyter Notebook | Latest | Interactive development |
| VS Code | Latest | Code editor |

---

## ⚙️ Setup Steps Performed

### Step 1 — Python Installation
- Downloaded Python 3.13 from [python.org](https://www.python.org)
- Enabled **"Add Python to PATH"** during installation
- Verified installation via terminal:
```bash
python --version
```

### Step 2 — Package Installation
Installed all core AI/ML libraries using pip:
```bash
py -m pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

### Step 3 — Verify Environment
Confirmed all libraries load correctly:
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
print("✅ Environment ready!")
```

### Step 4 — IDE Setup
- Installed **Visual Studio Code**
- Installed Python extension for IntelliSense and debugging
- Configured interpreter to use Python 3.13

---

## ✅ Environment Verification Output

```
NumPy     ✓ installed
Pandas    ✓ installed
Matplotlib✓ installed
Seaborn   ✓ installed
Scikit-learn ✓ installed

✅ AI Development Environment is ready!
```

---

## 💡 Key Learnings

- Understanding why virtual environments matter in Python development
- The difference between `pip` and `py -m pip` on Windows
- Why specific library versions matter in ML projects
- How PATH variables work and why they're critical for CLI tools

---

## 🏢 About DecodeLabs

**DecodeLabs** is a technology training organization based in Greater Lucknow, India, offering industrial AI/ML internships to prepare students for real-world engineering roles.

- 🌐 [www.decodelabs.tech](http://www.decodelabs.tech)
- 📧 decodelabs.tech@gmail.com

---

## 👤 Author

**Internship Batch:** 2026
**Domain:** Artificial Intelligence
**Track:** Supervised Learning → Recommendation Systems → Deep Learning

---

*"The environment is not just a setup — it's the foundation every model you will ever build rests upon."*
