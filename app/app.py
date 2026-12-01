import os, json, datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib, shap, gradio as gr

# ---------- load artifacts ----------
model = joblib.load("artifacts/rul_model.pkl")
FEATURES = json.load(open("artifacts/feature_columns.json"))
META = json.load(open("artifacts/model_metadata.json"))
SAMPLES = pd.read_csv("results/sample_engines.csv")
DEFAULTS = SAMPLES[FEATURES].median()
CAP = META["rul_cap"]
TH = META["risk_thresholds"]
explainer = shap.TreeExplainer(model)
os.makedirs("reports", exist_ok=True)

RAW_COLS = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
COLORS = {"LOW": "#2e9e5b", "MEDIUM": "#e6b800", "HIGH": "#e67300", "CRITICAL": "#c0392b"}
RECS = {
    "LOW": "Normal operation. Continue routine monitoring and scheduled inspections.",
    "MEDIUM": "Early degradation. Schedule a detailed inspection at the next planned maintenance window.",
    "HIGH": "Significant degradation. Plan maintenance soon and increase monitoring frequency.",
    "CRITICAL": "Imminent failure risk. Prioritise immediate inspection / removal from service per maintenance procedures.",
}
HISTORY = []

def risk_level(rul):
    if rul <= TH["CRITICAL"]: return "CRITICAL"
    if rul <= TH["HIGH"]: return "HIGH"
    if rul <= TH["MEDIUM"]: return "MEDIUM"
    return "LOW"

def log(source, rul, risk, values):
    HISTORY.append({"timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "source": source,
                    "predicted_rul": round(float(rul), 1), "risk": risk, **{f: float(v) for f, v in zip(FEATURES, values)}})

def badge(rul, risk):
    pct = int(100 * rul / CAP)
    c = COLORS[risk]
    return (f"<div style='padding:14px;border-radius:10px;border:2px solid {c}'>"
            f"<div style='font-size:22px;font-weight:700;color:{c}'>RISK: {risk}</div>"
            f"<div style='margin:8px 0;background:#ddd;border-radius:6px;height:16px'>"
            f"<div style='width:{pct}%;background:{c};height:16px;border-radius:6px'></div></div>"
            f"<div>Remaining useful life ≈ <b>{rul:.1f} cycles</b> (health {pct}% of {CAP}-cycle cap)</div></div>")

# ---------- Tab 1: single engine ----------
def predict_single(*vals):
    if any(v is None for v in vals):
        raise gr.Error("Please fill in all sensor values.")
    x = pd.DataFrame([vals], columns=FEATURES).astype(float)
    rul = float(np.clip(model.predict(x)[0], 0, CAP))
    risk = risk_level(rul)
    log("single", rul, risk, vals)
    plt.close("all")
    try:
        shap.plots.waterfall(explainer(x)[0], show=False)
        fig = plt.gcf(); fig.set_size_inches(8, 5); fig.tight_layout()
    except Exception:
        fig = None
    return f"{rul:.1f}", badge(rul, risk), f"**{risk}** — {RECS[risk]}", fig

def load_sample(unit):
    if unit is None or int(unit) not in SAMPLES["unit"].values:
        raise gr.Error("Pick an engine ID between 1 and 100.")
    row = SAMPLES[SAMPLES["unit"] == int(unit)].iloc[0]
    info = f"Loaded test engine {int(unit)} (cycle {int(row['cycle'])}). Actual (capped) RUL = {row['true_rul']:.0f}"
    return [float(row[f]) for f in FEATURES] + [info]

# ---------- Tab 2: analytics ----------
def analytics():
    plt.close("all")
    df = pd.DataFrame(HISTORY)
    if df.empty:
        return "No predictions yet — make some on the other tabs first.", None, None, None, pd.DataFrame()
    hi = df["risk"].isin(["HIGH", "CRITICAL"]).mean() * 100
    kpi = (f"### Total predictions: **{len(df)}**  |  Average RUL: **{df['predicted_rul'].mean():.1f}**  |  "
           f"Min RUL: **{df['predicted_rul'].min():.1f}**  |  HIGH/CRITICAL: **{hi:.0f}%**")
    f1, a1 = plt.subplots(figsize=(6, 4)); a1.hist(df["predicted_rul"], bins=20, color="#3b6fb6")
    a1.set_title("RUL distribution"); a1.set_xlabel("Predicted RUL (cycles)")
    f2, a2 = plt.subplots(figsize=(6, 4))
    counts = df["risk"].value_counts().reindex(list(COLORS), fill_value=0)
    a2.bar(counts.index, counts.values, color=[COLORS[k] for k in counts.index]); a2.set_title("Risk distribution")
    f3, a3 = plt.subplots(figsize=(6, 4))
    last = df.tail(15).reset_index(drop=True)
    a3.bar(last.index + 1, last["predicted_rul"], color=[COLORS[r] for r in last["risk"]])
    a3.set_title("Latest predictions (comparison)"); a3.set_xlabel("prediction #"); a3.set_ylabel("RUL")
    for f in (f1, f2, f3): f.tight_layout()
    return kpi, f1, f2, f3, df[["timestamp", "source", "predicted_rul", "risk"]].tail(50)

# ---------- Tab 3: batch CSV ----------
def batch_predict(file):
    if file is None:
        raise gr.Error("Upload a CSV first.")
    path = file if isinstance(file, str) else file.name
    df = pd.read_csv(path)
    if not set(FEATURES).issubset(df.columns):                       # maybe a raw NASA .txt file
        raw = pd.read_csv(path, sep=r"\s+", header=None)
        if raw.shape[1] == len(RAW_COLS):
            raw.columns = RAW_COLS; df = raw
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        raise gr.Error(f"Missing columns: {missing}")
    if "unit" in df.columns:                                          # use latest cycle per engine
        if "cycle" in df.columns: df = df.sort_values(["unit", "cycle"])
        df = df.groupby("unit").tail(1)
    preds = np.clip(model.predict(df[FEATURES].astype(float)), 0, CAP)
    risks = [risk_level(p) for p in preds]
    out = pd.DataFrame({"predicted_rul": preds.round(1), "risk": risks, "recommendation": [RECS[r] for r in risks]})
    if "unit" in df.columns: out.insert(0, "unit", df["unit"].values)
    for p, r, v in zip(preds, risks, df[FEATURES].values): log("batch", p, r, v)
    out_path = "reports/batch_predictions.csv"; out.to_csv(out_path, index=False)
    return out, out_path

# ---------- Tab 4: reports ----------
def make_csv():
    if not HISTORY: raise gr.Error("No predictions to export yet.")
    path = "reports/prediction_history.csv"
    pd.DataFrame(HISTORY).to_csv(path, index=False)
    return path

def make_pdf():
    if not HISTORY: raise gr.Error("No predictions to export yet.")
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    df = pd.DataFrame(HISTORY); st = getSampleStyleSheet()
    path = "reports/maintenance_report.pdf"
    doc = SimpleDocTemplate(path, pagesize=A4)
    t = META["metrics"]["test"]
    el = [Paragraph("Aircraft Engine Predictive Maintenance Report", st["Title"]),
          Paragraph(f"Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}", st["Normal"]), Spacer(1, 10),
          Paragraph(f"Model: {META['model']} on {META['dataset']} | Test MAE {t['MAE']:.2f}, RMSE {t['RMSE']:.2f}, R² {t['R2']:.3f}", st["Normal"]),
          Spacer(1, 10), Paragraph("Summary", st["Heading2"]),
          Paragraph(f"Total predictions: {len(df)} | Average RUL: {df['predicted_rul'].mean():.1f} | Min RUL: {df['predicted_rul'].min():.1f}", st["Normal"]),
          Paragraph("Risk counts: " + ", ".join(f"{k}: {v}" for k, v in df['risk'].value_counts().items()), st["Normal"]),
          Spacer(1, 10), Paragraph("Latest predictions", st["Heading2"])]
    rows = [["Time", "Source", "RUL", "Risk"]] + df.tail(25)[["timestamp", "source", "predicted_rul", "risk"]].astype(str).values.tolist()
    tbl = Table(rows, repeatRows=1)
    tbl.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3a5f")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                             ("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
    el += [tbl, Spacer(1, 14),
           Paragraph("Disclaimer: model trained on simulated NASA C-MAPSS data. Research prototype — not a certified maintenance system.", st["Italic"])]
    doc.build(el)
    return path

# ---------- UI ----------
with gr.Blocks(title="Aircraft Predictive Maintenance AI") as demo:
    gr.Markdown("# ✈️ Aircraft Predictive Maintenance AI\nEstimate engine Remaining Useful Life (RUL), risk level and maintenance action. "
                "*Prototype trained on simulated NASA C-MAPSS FD001 data — not a certified aviation system.*")
    with gr.Tabs():
        with gr.Tab("A. Engine prediction"):
            with gr.Row():
                unit_in = gr.Number(label="Test engine ID (1-100)", value=1, precision=0)
                load_btn = gr.Button("Load sample engine")
                sample_info = gr.Textbox(label="Sample info", interactive=False)
            inputs = []
            for i in range(0, len(FEATURES), 4):
                with gr.Row():
                    for f in FEATURES[i:i + 4]:
                        inputs.append(gr.Number(label=f, value=round(float(DEFAULTS[f]), 4)))
            pred_btn = gr.Button("Predict RUL", variant="primary")
            rul_out = gr.Textbox(label="Estimated RUL (cycles)", interactive=False)
            badge_out = gr.HTML()
            rec_out = gr.Markdown()
            shap_out = gr.Plot(label="Why this prediction? (SHAP)")
            load_btn.click(load_sample, [unit_in], inputs + [sample_info])
            pred_btn.click(predict_single, inputs, [rul_out, badge_out, rec_out, shap_out])
        with gr.Tab("B. Batch / risk monitoring"):
            gr.Markdown("Upload a CSV with the sensor columns (e.g. `results/sample_engines.csv`) or a raw NASA `test_FD001.txt`. "
                        "If a `unit` column exists, the latest cycle of each engine is used.")
            f_in = gr.File(label="CSV / TXT file", type="filepath")
            b_btn = gr.Button("Run batch prediction", variant="primary")
            b_tbl = gr.Dataframe(label="Predictions")
            b_file = gr.File(label="Download results")
            b_btn.click(batch_predict, [f_in], [b_tbl, b_file])
        with gr.Tab("C. Analytics"):
            r_btn = gr.Button("Refresh analytics", variant="primary")
            kpi = gr.Markdown()
            with gr.Row():
                p1, p2, p3 = gr.Plot(), gr.Plot(), gr.Plot()
            hist_tbl = gr.Dataframe(label="Prediction history (latest 50)")
            r_btn.click(analytics, None, [kpi, p1, p2, p3, hist_tbl])
        with gr.Tab("D. Reports"):
            with gr.Row():
                csv_btn = gr.Button("Generate CSV report"); pdf_btn = gr.Button("Generate PDF report")
            csv_file = gr.File(label="CSV report"); pdf_file = gr.File(label="PDF report")
            csv_btn.click(make_csv, None, csv_file); pdf_btn.click(make_pdf, None, pdf_file)
            gr.File(value=["artifacts/rul_model.pkl", "artifacts/feature_columns.json", "artifacts/model_metadata.json"],
                    label="Trained model + feature configuration")

if __name__ == "__main__":
    demo.launch(share=True)
