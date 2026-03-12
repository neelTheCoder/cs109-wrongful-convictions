import os
import json
import math
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OrdinalEncoder
from sklearn.model_selection import train_test_split
import google.generativeai as genai
from dotenv import load_dotenv

# ══════════════════════════════════════════════════════════════
# config
# ══════════════════════════════════════════════════════════════
load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

FEATURES = [
    'victim_sex', 'victim_race', 'relationship_1',
    'age_bin', 'year_bin', 'multiple_victims', 'multiple_suspects'
]

VALID = {
    'victim_sex':       ['Male', 'Female', 'Unknown'],
    'victim_race':      ['White', 'Black', 'Hispanic', 'Asian', 'Native American', 'Unknown'],
    'relationship_1':   ['Stranger', 'Spouse', 'Partner', 'Ex-Spouse', 'Parent', 'Child',
                         'Sibling', 'In-law', 'Other Family', 'Acquaintance', 'Friend',
                         'Neighbor', 'Employer', 'Employee', 'Gang Member', 'Unknown'],
    'age_bin':          ['0-17', '18-25', '26-35', '36-50', '51-65', '66+', 'Unknown'],
    'year_bin':         ['1980s', '1990s', '2000s', '2010s+', 'Unknown'],
    'multiple_victims': ['0', '1'],
    'multiple_suspects':['0', '1'],
}

DATA_PATH = os.path.join(os.path.dirname(__file__), 'data', 'combined_homicide_dataset.csv')

# ── Train model once at startup ───────────────────────────────
def train_model():
    df = pd.read_csv(DATA_PATH, dtype=str, low_memory=False)
    cat_cols = ['victim_sex', 'victim_race', 'relationship_1']
    df[cat_cols] = df[cat_cols].fillna('Unknown')
    df['victim_age'] = pd.to_numeric(df['victim_age'], errors='coerce')
    df['victim_age'] = df['victim_age'].fillna(df['victim_age'].median())
    df['crime_year'] = pd.to_numeric(df['crime_year'], errors='coerce')
    df['crime_year'] = df['crime_year'].fillna(df['crime_year'].median())
    df['multiple_victims']    = pd.to_numeric(df['multiple_victims'],  errors='coerce').fillna(0).astype(int)
    df['multiple_suspects']   = pd.to_numeric(df['multiple_suspects'], errors='coerce').fillna(0).astype(int)
    df['wrongful_conviction'] = df['wrongful_conviction'].astype(int)

    df['age_bin'] = pd.cut(df['victim_age'],
        bins=[0,17,25,35,50,65,110],
        labels=['0-17','18-25','26-35','36-50','51-65','66+'], right=True).astype(str)
    df['year_bin'] = pd.cut(df['crime_year'],
        bins=[1979,1989,1999,2009,2030],
        labels=['1980s','1990s','2000s','2010s+'], right=True).astype(str)

    wrongful = df[df['wrongful_conviction'] == 1]
    normal   = df[df['wrongful_conviction'] == 0]
    rate = 0.02
    w_train, _ = train_test_split(wrongful, test_size=0.2, random_state=42)
    n_train, _ = train_test_split(normal,   test_size=0.2, random_state=42)
    n_n_train  = min(math.floor(len(w_train) * (1-rate) / rate), len(n_train))
    train = pd.concat([w_train, n_train.sample(n_n_train, random_state=42)]).sample(frac=1, random_state=42)

    y_train = train['wrongful_conviction'].values
    oe = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
    oe.fit(train[FEATURES].astype(str))

    X_train = np.where(oe.transform(train[FEATURES].astype(str)) < 0, 0,
                       oe.transform(train[FEATURES].astype(str))).astype(int)
    nb = CategoricalNB(class_prior=[0.98, 0.02])
    nb.fit(X_train, y_train)
    return nb, oe

print("Training model...")
nb_model, encoder = train_model()
print("Model ready.")

# ── Gemini feature extraction ─────────────────────────────────
def extract_features_gemini(case_text: str) -> dict:
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.5-flash")

    prompt = f"""You are a criminal justice data analyst. Extract structured features from the homicide case description below.

Return ONLY a valid JSON object with exactly these keys and allowed values:

{{
  "victim_sex":        one of {VALID['victim_sex']},
  "victim_race":       one of {VALID['victim_race']},
  "relationship_1":    one of {VALID['relationship_1']},
  "age_bin":           one of {VALID['age_bin']},
  "year_bin":          one of {VALID['year_bin']},
  "multiple_victims":  "0" or "1",
  "multiple_suspects": "0" or "1"
}}

Rules:
- Use "Unknown" if a field cannot be determined from the text.
- "relationship_1" is the relationship of the SUSPECT to the VICTIM.
- "multiple_victims" is "1" if more than one person was killed.
- "multiple_suspects" is "1" if more than one person was investigated or charged.
- Return raw JSON only — no markdown, no explanation.

Case description:
{case_text}"""

    response = model.generate_content(prompt)
    raw = response.text.strip()
    # Strip markdown code fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    features = json.loads(raw.strip())

    # Validate and fall back to Unknown
    for key in FEATURES:
        if key not in features or features[key] not in VALID[key]:
            features[key] = 'Unknown' if key not in ['multiple_victims','multiple_suspects'] else '0'
    return features

# ── Inference ─────────────────────────────────────────────────
def predict_wrongful(features: dict) -> dict:
    row = pd.DataFrame([features])[FEATURES].astype(str)
    X = np.where(encoder.transform(row) < 0, 0, encoder.transform(row)).astype(int)
    prob = nb_model.predict_proba(X)[0][1]
    label = "Wrongful Conviction Risk" if prob >= 0.50 else "Standard Conviction"
    return {"probability": round(float(prob), 4), "label": label}

# ══════════════════════════════════════════════════════════════
# Flask app
# ══════════════════════════════════════════════════════════════

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    case_text = data.get("case_text", "").strip()
    if not case_text:
        return jsonify({"error": "No case text provided."}), 400
    if not GEMINI_API_KEY:
        return jsonify({"error": "GEMINI_API_KEY is not set in app.py."}), 500
    try:
        features = extract_features_gemini(case_text)
        result   = predict_wrongful(features)
        return jsonify({"features": features, "result": result})
    except json.JSONDecodeError:
        return jsonify({"error": "Gemini returned malformed JSON. Try rephrasing the case."}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5050)