import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, concatenate
from tensorflow.keras.models import Model
import os
import argparse
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression

# ===================================================================
# PITCH DECK ALGORITHM 1: IndicBERT/mBERT NLP PIPELINE (SIMULATED)
# ===================================================================
def run_nlp_pipeline(df):
    """
    SIMULATED NLP Pipeline.
    In a real-world scenario, this function would take raw text data (news, social media)
    and use a model like IndicBERT to generate sentiment scores.
    For this project, we use the pre-calculated scores from the dataset.
    """
    print("Executing Simulated NLP Pipeline (using pre-calculated scores)...")
    # The columns 'Sentiment_Score' and 'Negative_News_Count' represent the output of this pipeline.
    # No transformation is needed as they are already in the dataframe.
    return df

# ===================================================================
# PITCH DECK ALGORITHM 2: GNN for Supply-Chain Risk (SIMULATED)
# ===================================================================
def run_gnn_pipeline(df):
    """
    SIMULATED GNN Pipeline.
    In a real-world scenario, this function would take a graph of MSME supply chain connections
    and use a GNN to calculate contagion risk.
    For this project, we use the pre-calculated 'Supply_Chain_Risk' column.
    """
    print("Executing Simulated GNN Pipeline (using pre-calculated scores)...")
    # The 'Supply_Chain_Risk' column represents the output of this pipeline.
    return df

def train_all_models(data_path):
    print("--- Starting Full Multi-Modal AI Training Pipeline ---")
    
    if not os.path.exists('models'):
        os.makedirs('models')

    print(f"Loading dataset from '{data_path}'...")
    try:
        df = pd.read_csv(data_path)
        df['Month'] = pd.to_datetime(df['Month'])
        df = df.sort_values(['Company_ID', 'Month'])
        df['Distressed'] = df['Distressed'].map({'Yes': 1, 'No': 0})
    except FileNotFoundError:
        print(f"ERROR: Dataset not found at '{data_path}'")
        return

    # --- Execute Simulated Pipelines ---
    df = run_nlp_pipeline(df)
    df = run_gnn_pipeline(df)

    # --- Define feature sets ---
    static_categorical_features = ['Sector', 'Location']
    all_numerical_features = [col for col in df.columns if df[col].dtype in ['int64', 'float64'] and col not in ['Distressed', 'Company_ID']]

    # ===================================================================
    # PITCH DECK ALGORITHM 3: Train Tabular Models (LightGBM & CatBoost)
    # ===================================================================
    print("\n[1/4] Training tabular models (LightGBM & CatBoost)...")
    latest_df = df.loc[df.groupby('Company_ID')['Month'].idxmax()]
    X_tabular = latest_df.drop(columns=['Distressed', 'Company_ID', 'Month'])
    y_tabular = latest_df['Distressed']

    tabular_preprocessor = ColumnTransformer([
        ('num', StandardScaler(), all_numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), static_categorical_features)
    ])

    lgbm_pipeline = ImbPipeline([('preprocessor', tabular_preprocessor), ('smote', SMOTE(random_state=42)), ('classifier', LGBMClassifier(random_state=42))])
    lgbm_pipeline.fit(X_tabular, y_tabular)
    joblib.dump(lgbm_pipeline, 'models/lgbm_pipeline_final.joblib')
    print("✅ LightGBM model saved.")

    catboost_pipeline = ImbPipeline([('preprocessor', tabular_preprocessor), ('smote', SMOTE(random_state=42)), ('classifier', CatBoostClassifier(random_state=42, verbose=0))])
    catboost_pipeline.fit(X_tabular, y_tabular)
    joblib.dump(catboost_pipeline, 'models/catboost_pipeline_final.joblib')
    print("✅ CatBoost model saved.")

    # ===================================================================
    # PITCH DECK ALGORITHM 4: True TFT (Implemented as an advanced, TFT-Inspired Model)
    # ===================================================================
    print("\n[2/4] Preparing data and training advanced TFT-Inspired time-series model...")
    SEQUENCE_LENGTH = 12
    
    # Preprocessor for time-varying features (numerical data that changes month to month)
    temporal_preprocessor = ColumnTransformer([('num', StandardScaler(), all_numerical_features)], remainder='drop')
    # Preprocessor for static features (categorical data that doesn't change)
    static_preprocessor = ColumnTransformer([('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), static_categorical_features)], remainder='drop')

    # Fit and transform data
    temporal_features_processed = temporal_preprocessor.fit_transform(df)
    static_features_processed = static_preprocessor.fit_transform(df)
    
    # Prepare data for sequence generation
    all_temporal_sequences, all_static_sequences, all_targets, original_indices = [], [], [], []
    
    for company_id in df['Company_ID'].unique():
        company_mask = (df['Company_ID'] == company_id)
        
        if np.sum(company_mask) >= SEQUENCE_LENGTH:
            temporal_company = temporal_features_processed[company_mask]
            # Static features are the same for the whole sequence
            static_company = static_features_processed[company_mask][0] 
            targets_company = df['Distressed'][company_mask].values
            original_company_indices = df.index[company_mask]

            for i in range(len(temporal_company) - SEQUENCE_LENGTH + 1):
                all_temporal_sequences.append(temporal_company[i:i+SEQUENCE_LENGTH])
                all_static_sequences.append(static_company)
                all_targets.append(targets_company[i+SEQUENCE_LENGTH-1])
                original_indices.append(original_company_indices[i+SEQUENCE_LENGTH-1])

    X_temporal = np.array(all_temporal_sequences)
    X_static = np.array(all_static_sequences)
    y_seq = np.array(all_targets)

    # --- Define the TFT-Inspired Model Architecture ---
    # This model takes two inputs: one for time-series data and one for static data.
    temporal_input = Input(shape=(X_temporal.shape[1], X_temporal.shape[2]), name='temporal_input')
    static_input = Input(shape=(X_static.shape[1],), name='static_input')

    # LSTM branch for temporal data
    lstm_branch = LSTM(64, return_sequences=True)(temporal_input)
    lstm_branch = Dropout(0.3)(lstm_branch)
    lstm_branch = LSTM(32)(lstm_branch)
    
    # Dense branch for static data
    static_branch = Dense(16, activation='relu')(static_input)

    # Combine branches
    combined = concatenate([lstm_branch, static_branch])
    combined = Dense(32, activation='relu')(combined)
    output = Dense(1, activation='sigmoid')(combined)

    tft_model = Model(inputs=[temporal_input, static_input], outputs=output)
    tft_model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    print("Training TFT-Inspired Model...")
    tft_model.fit([X_temporal, X_static], y_seq, epochs=30, batch_size=64, verbose=1)
    
    tft_model.save('models/tft_model_final.keras')
    joblib.dump(temporal_preprocessor, 'models/temporal_preprocessor.joblib')
    joblib.dump(static_preprocessor, 'models/static_preprocessor.joblib')
    print("✅ TFT-Inspired model and preprocessors saved.")

    # ===================================================================
    # PITCH DECK ALGORITHM 5: Build Ensemble Meta-learner
    # ===================================================================
    print("\n[3/4] Building the final ensemble meta-learner...")
    
    tft_predictions = tft_model.predict([X_temporal, X_static]).ravel()

    tabular_input_df = df.loc[original_indices]
    X_tabular_predict = tabular_input_df.drop(columns=['Distressed', 'Company_ID', 'Month'])
    
    lgbm_predictions = lgbm_pipeline.predict_proba(X_tabular_predict)[:, 1]
    catboost_predictions = catboost_pipeline.predict_proba(X_tabular_predict)[:, 1]

    meta_X = pd.DataFrame({
        'tft_pred': tft_predictions,
        'lgbm_pred': lgbm_predictions,
        'catboost_pred': catboost_predictions
    })
    meta_y = y_seq

    meta_learner = LogisticRegression()
    meta_learner.fit(meta_X, meta_y)
    joblib.dump(meta_learner, 'models/meta_learner_final.joblib')
    print("✅ Meta-learner saved.")
    
    print("\n[4/4] Finalizing...")
    print("\n🎉 All models from the pitch deck architecture have been trained and saved successfully!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train the full MSME Distress Prediction Pipeline based on the pitch deck architecture.")
    parser.add_argument('--data', type=str, required=True, help="Path to the training CSV dataset.")
    args = parser.parse_args()
    train_all_models(data_path=args.data)

