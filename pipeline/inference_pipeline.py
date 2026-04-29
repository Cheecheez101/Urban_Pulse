import joblib
import numpy as np
from tensorflow.keras.models import load_model
import xgboost as xgb

# Load artifacts
lstm_model = load_model("models/lstm_demand_forecast_2026_04_29.keras")
xgb_model = xgb.XGBRegressor()
xgb_model.load_model("models/xgb_residual_corrector.json")

feature_scaler = joblib.load("models/feature_scaler.pkl")
target_scaler = joblib.load("models/target_scaler.pkl")

def inference_pipeline(X_input):
    # Scale features
    X_scaled = feature_scaler.transform(X_input)

    # LSTM prediction
    lstm_pred_scaled = lstm_model.predict(X_scaled)
    lstm_pred = target_scaler.inverse_transform(lstm_pred_scaled)

    # Residual correction
    xgb_resid = xgb_model.predict(X_scaled.reshape(X_scaled.shape[0], -1))
    final_pred = lstm_pred.flatten() + xgb_resid

    return final_pred
