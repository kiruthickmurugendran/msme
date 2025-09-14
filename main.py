import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import os
import uvicorn
import typer
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from typing_extensions import Annotated

# --- Configuration ---
MODELS_DIR = 'models'
PREDICTION_RESULTS_FILE = 'prediction_results.csv'
SEQUENCE_LENGTH = 12

# --- FastAPI & Typer App Initialization ---
api = FastAPI(title="MSME AI Decision Dashboard API")
cli = typer.Typer()

class Models:
    """A class to hold all loaded models and preprocessors to avoid loading them repeatedly."""
    lgbm_pipeline = None
    catboost_pipeline = None
    tft_model = None
    temporal_preprocessor = None
    static_preprocessor = None
    meta_learner = None
    loaded = False

models = Models()

def load_all_models():
    """Loads all model components from disk into the global 'models' object."""
    if models.loaded:
        return
    print("--- Loading all trained models ---")
    try:
        models.lgbm_pipeline = joblib.load(os.path.join(MODELS_DIR, 'lgbm_pipeline_final.joblib'))
        models.catboost_pipeline = joblib.load(os.path.join(MODELS_DIR, 'catboost_pipeline_final.joblib'))
        models.tft_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, 'tft_model_final.keras'))
        models.temporal_preprocessor = joblib.load(os.path.join(MODELS_DIR, 'temporal_preprocessor.joblib'))
        models.static_preprocessor = joblib.load(os.path.join(MODELS_DIR, 'static_preprocessor.joblib'))
        models.meta_learner = joblib.load(os.path.join(MODELS_DIR, 'meta_learner_final.joblib'))
        models.loaded = True
        print("✅ All models loaded successfully.")
    except FileNotFoundError as e:
        print(f"🚨 Error loading models: {e}")
        print("👉 Please run the training script ('train_models.py') first to generate the model files.")
        raise

def predict_distress(company_df: pd.DataFrame) -> float:
    """
    Predicts the distress probability for a single company using the full ensemble.
    """
    # 1. Tabular Predictions (LGBM & CatBoost) on the latest data
    latest_data = company_df.iloc[[-1]].drop(columns=['Company_ID', 'Month'], errors='ignore')
    lgbm_pred = models.lgbm_pipeline.predict_proba(latest_data)[:, 1][0]
    catboost_pred = models.catboost_pipeline.predict_proba(latest_data)[:, 1][0]

    # 2. Time-Series Prediction (TFT-Inspired Model)
    if len(company_df) < SEQUENCE_LENGTH:
        # If not enough data for a full sequence, we can't use the TFT model.
        # In this case, we'll create a simpler meta-prediction.
        tft_pred = (lgbm_pred + catboost_pred) / 2 # Fallback prediction
    else:
        sequence_data = company_df.tail(SEQUENCE_LENGTH)
        
        # Preprocess temporal (numerical) and static (categorical) features separately
        temporal_features = models.temporal_preprocessor.transform(sequence_data)
        static_features = models.static_preprocessor.transform(sequence_data.iloc[[0]]) # Static features are the same

        # Reshape for the model which expects two inputs
        X_temporal = np.expand_dims(temporal_features, axis=0)
        X_static = static_features

        tft_pred = models.tft_model.predict([X_temporal, X_static], verbose=0)[0][0]

    # 3. Final Meta-Learner Prediction
    meta_features = pd.DataFrame({
        'tft_pred': [tft_pred],
        'lgbm_pred': [lgbm_pred],
        'catboost_pred': [catboost_pred]
    })
    final_prediction = models.meta_learner.predict_proba(meta_features)[:, 1][0]
    
    return final_prediction

@cli.command(help="Run predictions on an input CSV file and save the results.")
def predict(input_file: Annotated[str, typer.Option("--input", help="Path to the input CSV data for prediction.")]):
    load_all_models()
    print(f"--- Running predictions on {input_file} ---")
    
    try:
        df = pd.read_csv(input_file)
        df['Month'] = pd.to_datetime(df['Month'])
    except FileNotFoundError:
        print(f"🚨 Error: Input file not found at '{input_file}'")
        raise typer.Exit(code=1)

    all_predictions = []
    company_ids = df['Company_ID'].unique()
    
    for i, company_id in enumerate(company_ids):
        print(f"Predicting for {company_id} ({i+1}/{len(company_ids)})...")
        company_df = df[df['Company_ID'] == company_id].sort_values('Month')
        probability = predict_distress(company_df)
        all_predictions.append({'Company_ID': company_id, 'Distress_Probability': probability})

    results_df = pd.DataFrame(all_predictions)
    results_df.to_csv(PREDICTION_RESULTS_FILE, index=False)
    print(f"✅ Predictions saved to '{PREDICTION_RESULTS_FILE}'")

@cli.command(help="Launch the FastAPI Decision Dashboard.")
def dashboard():
    print("--- Starting Decision Dashboard ---")
    print(f"Navigate to http://127.0.0.1:8000 in your browser.")
    uvicorn.run(api, host="127.0.0.1", port=8000)

@api.get("/api/results", response_class=JSONResponse)
def get_results():
    """API endpoint to provide categorized results to the frontend."""
    try:
        df = pd.read_csv(PREDICTION_RESULTS_FILE)
        
        # Define risk categories
        healthy = df[df['Distress_Probability'] <= 0.4].shape[0]
        nearly_risk = df[(df['Distress_Probability'] > 0.4) & (df['Distress_Probability'] <= 0.75)].shape[0]
        at_risk = df[df['Distress_Probability'] > 0.75].shape[0]

        return {
            "total_companies": len(df),
            "healthy": healthy,
            "nearly_risk": nearly_risk,
            "at_risk": at_risk
        }
    except FileNotFoundError:
        return JSONResponse(status_code=404, content={"error": f"'{PREDICTION_RESULTS_FILE}' not found. Run the 'predict' command first."})

@api.get("/", response_class=FileResponse)
def serve_dashboard():
    """Serves the main HTML dashboard page."""
    return FileResponse('index.html')

if __name__ == '__main__':
    cli()

