# Wrongful Conviction Analyzer

A locally hosted web app that takes a free-text homicide case description, uses the Gemini LLM to extract structured case features, and runs a Naive Bayes classifier to estimate the probability of a wrongful conviction.

Built for CS109 (Probability for Computer Scientists) at Stanford University.

![Website Photo](website.png)

---

## How It Works

1. You paste a homicide case description into the web interface
2. Gemini 2.0 Flash extracts 7 structured features from the text (victim demographics, suspect relationship, case decade, etc.)
3. A Categorical Naive Bayes model — trained on 94,419 homicide cases — computes P(wrongful conviction | features)
4. The result is displayed as a probability with the extracted features shown for verification

---

## Models

### Primary: Categorical Naive Bayes
Applies Bayes' theorem with an explicit prior P(wrongful) = 0.02, reflecting the real-world base rate of wrongful convictions. The posterior is:

```
P(wrongful | x) = P(x | wrongful) * P(wrongful) / P(x)
```

Because the prior is so low, the likelihood ratio across all features must exceed 49 to reach the 0.50 decision threshold — making the model intentionally conservative and high-precision.

### Validation: Logistic Regression
A separate logistic regression with `class_weight='balanced'` was used to derive interpretable θ weights (log-odds) for each feature. These weights informed which features are most predictive and are documented in the writeup.

---

## Data Sources

| Dataset | Source | Label | Rows |
|---|---|---|---|
| California DOJ Homicide Records | [openjustice.doj.ca.gov/data](https://openjustice.doj.ca.gov/data) | y=0 (standard conviction) | 92,488 |
| National Registry of Exonerations | [exonerationregistry.org](https://exonerationregistry.org) | y=1 (wrongful conviction) | 1,931 |

Both datasets were filtered to Murder and Manslaughter cases only. Only features present and consistently encoded in **both** datasets were retained, to avoid data leakage and spurious signals.

---

## Features

| Feature | Type | Values |
|---|---|---|
| `victim_sex` | Categorical | Male, Female, Unknown |
| `victim_race` | Categorical | White, Black, Hispanic, Asian, Native American, Unknown |
| `relationship_1` | Categorical | Stranger, Spouse, Acquaintance, Friend, Child, … |
| `age_bin` | Binned | 0–17, 18–25, 26–35, 36–50, 51–65, 66+ |
| `year_bin` | Binned | 1980s, 1990s, 2000s, 2010s+ |
| `multiple_victims` | Binary | 0, 1 |
| `multiple_suspects` | Binary | 0, 1 |

Excluded features and reasons:
- **Weapon**: Not recorded by NRE → all exoneration rows = Unknown → data leakage (confirmed θ = +10.07)
- **Crime type**: Zero variance after filtering to Murder/Manslaughter only
- **Geography**: Not standardized across datasets → potential confounding proxy

---

## Key Findings (Logistic Regression θ weights)

**Toward wrongful conviction:**
| Feature | θ | Odds Ratio |
|---|---|---|
| Stranger relationship | +5.75 | 315× |
| Unknown relationship | +4.75 | 115× |
| Spouse relationship | +4.69 | 109× |
| Single suspect (0) | +2.50 | 12× |
| Victim age 0–17 | +0.98 | 2.65× |

**Away from wrongful conviction:**
| Feature | θ | Odds Ratio |
|---|---|---|
| Multiple suspects (1) | −5.32 | 0.005× |
| Acquaintance relationship | −4.19 | 0.015× |
| 2010s+ case year | −3.21 | 0.040× |
| Victim age 66+ | −3.00 | 0.050× |

---

## Project Structure

```
CS109_project/
├── app.py                        # Flask server + model training + Gemini extraction
├── index.html                    # Frontend UI
├── model.py                      # Standalone model evaluation script
├── clean_data.py                 # Data cleaning and dataset merging
├── requirements.txt
├── writeup.tex                   # LaTeX writeup
├── logistic_regression_weights.csv
├── cm_naive_bayes.png
├── cm_logistic_regression.png
└── data/
    ├── combined_homicide_dataset.csv   # merged output of clean_data.py
    ├── convic_data-4.csv               # CA DOJ raw data
    └── exon_data-4.csv                 # NRE raw data
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate the dataset

```bash
python clean_data.py
```

This reads `data/convic_data-4.csv` and `data/exon_data-4.csv` and writes `data/combined_homicide_dataset.csv`.

### 3. (Optional) Run standalone model evaluation

```bash
python model.py
```

Prints accuracy, ROC-AUC, classification report, confusion matrix, and top θ weights. Saves `cm_naive_bayes.png`, `cm_logistic_regression.png`, and `logistic_regression_weights.csv`.

### 4. Configure API key

Open `app.py` and set your Gemini API key:

```python
GEMINI_API_KEY = "your-key-here"
```

Get a free key at [aistudio.google.com](https://aistudio.google.com).

### 5. Run the web app

```bash
python app.py
```

Open [http://localhost:5050](http://localhost:5050) in your browser.

---

## Model Performance

| Model | Accuracy | Baseline | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| Naive Bayes | 0.983 | 0.980 | 0.923 | 0.18 | 0.96 | 0.30 |
| Logistic Regression | 0.831 | 0.980 | 0.928 | 0.87 | 0.10 | 0.17 |

The near-identical ROC-AUC (~0.92–0.93) indicates both models rank wrongful cases equally well. The difference in recall is entirely explained by the prior: NB uses P(wrongful) = 0.02 while LR uses class_weight='balanced' (implicit 50/50). Accuracy alone is misleading under 2% class imbalance — a model predicting "not wrongful" for every case scores 97.95%.

---

## Example Test Cases

**High wrongful conviction risk:**
> In 1986, a 22-year-old white male was found stabbed to death in a parking lot. The victim had no known connection to any suspects. A single man was arrested within 48 hours based on witness testimony. No other individuals were investigated or charged.

**Low wrongful conviction risk:**
> In 2019, a 71-year-old woman was killed in her home. Her longtime acquaintance of 20 years was identified as a suspect along with two other individuals who were also investigated. Multiple witnesses and forensic DNA evidence were collected. All three were charged and convicted.

---

## Limitations

- The training data conflates California convictions (y=0) with national exonerations (y=1). Features correlated with California demographics may act as proxies, not causal signals.
- The model uses victim-side features only — suspect demographics and case investigation quality are not captured.
- `year_bin_nan` appeared as a high-weight artifact (θ = +5.06) in earlier runs, reflecting missing crime year in older NRE records. Rows with null `crime_year` should be dropped in future iterations.
- Gemini feature extraction may misparse ambiguous case descriptions — always verify the extracted features shown in the UI.

---

*CS109 Final Project · Neel Ahuja · Stanford University · March 2026*
