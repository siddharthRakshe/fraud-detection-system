import joblib
import shap
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"

model = joblib.load(MODEL_DIR / "xgboost_model.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")

explainer = shap.TreeExplainer(model)