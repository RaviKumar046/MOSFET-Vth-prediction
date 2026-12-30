"""Flask app: estimate NMOS threshold voltage from an ID-VGS transfer curve."""
import importlib.util
import io
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent

spec = importlib.util.spec_from_file_location("features", ROOT / "python" / "04_feature_extraction.py")
features = importlib.util.module_from_spec(spec)
spec.loader.exec_module(features)

model = joblib.load(ROOT / "models" / "best_model.pkl")
model.set_params(model__n_jobs=1)  # one core is enough for a single prediction

# Ranges covered by the training simulations
RANGES = {"w": (2, 50), "l": (0.5, 5), "vds": (0.5, 2.5), "temp": (-20, 125)}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024  # 1 MB


@app.get("/")
def home():
    return send_from_directory(ROOT / "static", "index.html")


@app.get("/api/samples")
def samples():
    table = pd.read_csv(ROOT / "samples" / "conditions.csv")
    return jsonify([
        {
            "name": row["name"],
            "w": float(row["W"]), "l": float(row["L"]),
            "vds": float(row["VDS"]), "temp": float(row["TEMP"]),
            "csv": (ROOT / "samples" / f"{row['name']}.csv").read_text(),
        }
        for _, row in table.iterrows()
    ])


def error(message):
    return jsonify(error=message), 400


@app.post("/api/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error("Send the request as JSON.")
    try:
        cond = {key: float(data[key]) for key in RANGES}
    except (KeyError, TypeError, ValueError):
        return error("Enter a number for W, L, VDS and temperature.")
    if not all(math.isfinite(v) for v in cond.values()) or cond["w"] <= 0 or cond["l"] <= 0:
        return error("W and L must be positive, and all values finite.")

    try:
        curve = pd.read_csv(io.StringIO(str(data.get("csv", "")))).iloc[:, :2]
        curve.columns = ["VGS", "ID"]
        curve = curve.apply(pd.to_numeric, errors="coerce")
        curve = curve.replace([math.inf, -math.inf], math.nan).dropna()
        curve = curve.sort_values("VGS").drop_duplicates("VGS")
    except (ValueError, pd.errors.ParserError):
        return error("Could not read the file. It needs two comma-separated columns: VGS, ID.")
    if len(curve) < 20 or curve.VGS.min() > 0.5 or curve.VGS.max() < 2.5:
        return error("The curve needs at least 20 points and must cover VGS from 0.5 V to 2.5 V.")

    row = pd.Series({"sim_id": "user", "group_id": "user", "W_um": cond["w"], "L_um": cond["l"],
                     "VDS_V": cond["vds"], "TEMP_C": cond["temp"]})
    feats = features.extract_features_from_curve(row, curve)
    predicted = float(model.predict(pd.DataFrame([feats])[list(model.feature_names_in_)])[0])
    reference = feats["Extracted_Vth"]

    return jsonify(
        predicted=predicted,
        reference=None if math.isnan(reference) else reference,
        outside=[k.upper() for k, (lo, hi) in RANGES.items() if not lo <= cond[k] <= hi],
        curve=curve.values.tolist(),
    )


if __name__ == "__main__":
    app.run(debug=False)
