# ==================================================================================================
# COMPLETE FLASK BACKEND FOR KDD IDS ANALYSIS
#
# Dependencies required:
# pip install flask flask-cors numpy pandas scikit-learn xgboost tensorflow
#
# To run:
# 1. Ensure KDDTrain+.txt.zip and KDDTest+.txt.zip are in the same directory.
# 2. python app.py
# 3. Access the analysis via your frontend at http://localhost:5000/run-kdd-analysis
# ==================================================================================================

import time
import json
import warnings
from flask import Flask, jsonify, request
from flask_cors import CORS
import numpy as np
import pandas as pd
from itertools import product

# --- ML Libraries ---
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
# Suppress specific TensorFlow/Keras warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Suppress TensorFlow verbosity
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
# Suppress general Python warnings for cleaner server output
warnings.filterwarnings('ignore') 

# --- Flask Setup ---
app = Flask(__name__)
# Enable CORS to allow the React frontend to communicate with this server
CORS(app) 

# Define columns once for both files
columns = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds", "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "label", "difficulty"
]


# --- Helper Function: Preprocessing ---

def preprocess_data(df, encoder=None, is_train=True):
    """Applies common preprocessing steps to both train and test data."""
    df.columns = columns
    df.drop(["difficulty"], axis=1, inplace=True)

    # Encode categorical features
    categorical_cols = ["protocol_type", "service", "flag"]

    if is_train:
        # Fit encoders on training set
        encoder = {}
        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoder[col] = le
    else:
        # Transform test set using fitted encoders
        for col in categorical_cols:
            le = encoder[col]
            # Handle unknown labels in test set by transforming them to the first class (or handling as unknown)
            df[col] = df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
            df[col] = le.transform(df[col])


    # Encode label: 0 = normal, 1 = attack
    df["label"] = df["label"].apply(lambda x: 0 if x.strip() == "normal" else 1)

    # Feature engineering (Ensure data types are correct before math operations)
    numeric_features = ["src_bytes", "dst_bytes", "count", "srv_count"]
    for col in numeric_features:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # Apply the feature engineering steps from the original script
    df['feature_sum'] = df['src_bytes'] + df['dst_bytes'] + df['count']
    df['feature_product'] = df['src_bytes'] * df['dst_bytes']
    df['feature_ratio'] = df['src_bytes'] / (df['dst_bytes'] + 1e-6)
    df['feature_square'] = df['count'] ** 2
    df['feature_log'] = np.log(df['srv_count'].clip(lower=1) + 1e-6)

    df.drop(numeric_features, axis=1, inplace=True)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Impute NaNs using mean
    df.fillna(df.mean(numeric_only=True), inplace=True)

    X = df.drop(columns=["label"])
    y = df["label"]

    return X, y, encoder


# --- Helper Function: Ensemble Weight Search ---

def find_best_weights_normalized(y_probas, y_true):
    """Searches for optimal weights (summing to 1) for the ensemble based on validation accuracy."""
    best_acc = 0
    best_w = None
    # Grid search steps (0.0, 0.1, 0.2, ..., 1.0)
    steps = np.arange(0.0, 1.1, 0.1) 

    for w_rf in steps:
        for w_xgb in steps:
            for w_auto in steps:
                w_mlp = 1.0 - w_rf - w_xgb - w_auto

                # Ensure weights are valid (between 0 and 1)
                if w_mlp < -1e-6 or w_mlp > 1.0 + 1e-6:
                    continue
                
                # Normalize to ensure sum is exactly 1.0
                current_weights_sum = w_rf + w_xgb + w_auto + w_mlp
                if abs(current_weights_sum - 1.0) > 1e-6:
                    # In floating point math, ensure the sum is close to 1
                    continue
                
                current_weights = (w_rf, w_xgb, w_auto, w_mlp)

                # Calculate combined probability
                y_comb_proba = (
                    y_probas[0] * w_rf + 
                    y_probas[1] * w_xgb +
                    y_probas[2] * w_auto + 
                    y_probas[3] * w_mlp
                )
                
                # Predict and calculate accuracy
                y_comb = np.where(y_comb_proba >= 0.5, 1, 0)
                acc = accuracy_score(y_true, y_comb)

                if acc > best_acc:
                    best_acc = acc
                    best_w = current_weights
    
    # Fallback to equal weights if no better combination is found (shouldn't happen with the grid)
    if best_w is None:
        best_w = (0.25, 0.25, 0.25, 0.25)
        
    return best_w, best_acc


# --- Main ML Execution Logic ---

def run_full_kdd_analysis():
    """
    Executes the entire IDS analysis pipeline.
    This function replaces the mock data in the original API server.
    """
    start_time = time.time()
    print("\n--- Starting KDD IDS Analysis ---")
    
    try:
        # --- 1. Load Data ---
        # Note: These files must be accessible to the running Flask server
        df_train = pd.read_csv("KDDTrain+.txt.zip", header=None)
        df_test = pd.read_csv("KDDTest+.txt.zip", header=None)
    except Exception as e:
        print(f"Error loading KDD files. Check if 'KDDTrain+.txt.zip' and 'KDDTest+.txt.zip' exist. Error: {e}")
        raise RuntimeError("Data file loading failed.")


    # --- 2. Preprocess Data ---
    # Preprocess Training Data (Fit encoders)
    X_train_orig, y_train, encoder = preprocess_data(df_train, is_train=True)
    # Preprocess Testing Data (Use fitted encoders, DO NOT fit)
    X_test_orig, y_test, _ = preprocess_data(df_test, encoder=encoder, is_train=False)


    # --- 3. Standardization & PCA ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_orig)
    X_test_scaled = scaler.transform(X_test_orig)

    n_components_pca = min(10, X_train_scaled.shape[1])
    pca = PCA(n_components=n_components_pca)

    X_train = pca.fit_transform(X_train_scaled)
    X_test = pca.transform(X_test_scaled)


    # --- 4. Train Individual Models ---
    print("Training Individual Models (RF, XGB, Autoencoder, MLP)...")
    
    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_rf_proba = rf.predict_proba(X_test)[:, 1]
    y_rf_acc = accuracy_score(y_test, (y_rf_proba > 0.5).astype(int))

    # XGBoost
    xgb_model = xgb.XGBClassifier(n_estimators=100, use_label_encoder=False, eval_metric="logloss", random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, y_train)
    y_xgb_proba = xgb_model.predict_proba(X_test)[:, 1]
    y_xgb_acc = accuracy_score(y_test, (y_xgb_proba > 0.5).astype(int))

    # Autoencoder (Anomaly Detection)
    X_train_normal = X_train[y_train == 0]
    autoencoder = Sequential([
        Dense(32, activation="relu", input_shape=(X_train.shape[1],)),
        Dense(16, activation="relu"),
        Dense(8, activation="relu"),
        Dense(16, activation="relu"),
        Dense(32, activation="relu"),
        Dense(X_train.shape[1], activation="sigmoid")
    ])
    autoencoder.compile(optimizer="adam", loss="mse")
    autoencoder.fit(X_train_normal, X_train_normal, epochs=20, batch_size=32, validation_split=0.1, verbose=0)

    X_test_pred = autoencoder.predict(X_test, verbose=0)
    reconstruction_error = np.mean(np.square(X_test_pred - X_test), axis=1)

    # Normalize reconstruction error for ensemble score (0 to 1) - lower error is better, so flip the score
    # We want attack probabilities, so higher error means higher probability of attack (1)
    y_auto_proba = (reconstruction_error - reconstruction_error.min()) / (reconstruction_error.max() - reconstruction_error.min() + 1e-6)
    
    # Calculate binary prediction for accuracy reporting using threshold (as per original script)
    threshold = np.percentile(reconstruction_error, 100 - (y_train.sum() / len(y_train) * 100 * 1.5))
    y_auto_pred = np.where(reconstruction_error > threshold, 1, 0)
    y_auto_acc = accuracy_score(y_test, y_auto_pred)

    # MLP
    mlp = Sequential([
        Dense(64, activation="relu", input_shape=(X_train.shape[1],)),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dropout(0.3),
        Dense(16, activation="relu"),
        Dense(1, activation="sigmoid")
    ])
    mlp.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    mlp.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.1, verbose=0)
    y_mlp_proba = mlp.predict(X_test, verbose=0).flatten()
    y_mlp_acc = accuracy_score(y_test, (y_mlp_proba > 0.5).astype(int))


    # --- 5. Automated Ensemble Weights (Trained on Validation Split) ---
    X_train_sub, X_val, y_train_sub, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

    # Predictions/Scores on validation set
    y_rf_val_proba = rf.predict_proba(X_val)[:, 1]
    y_xgb_val_proba = xgb_model.predict_proba(X_val)[:, 1]
    reconstruction_error_val = np.mean(np.square(autoencoder.predict(X_val, verbose=0) - X_val), axis=1)
    y_auto_val_proba = (reconstruction_error_val - reconstruction_error_val.min()) / (reconstruction_error_val.max() - reconstruction_error_val.min() + 1e-6)
    y_mlp_val_proba = mlp.predict(X_val, verbose=0).flatten()

    y_val_probas = [y_rf_val_proba, y_xgb_val_proba, y_auto_val_proba, y_mlp_val_proba]

    best_weights_tuple, best_val_acc = find_best_weights_normalized(y_val_probas, y_val)
    
    # Apply best weights on Test Set using PROBABILITIES
    y_test_probas = [y_rf_proba, y_xgb_proba, y_auto_proba, y_mlp_proba]

    y_ensemble_proba = (
        best_weights_tuple[0] * y_test_probas[0] + 
        best_weights_tuple[1] * y_test_probas[1] +
        best_weights_tuple[2] * y_test_probas[2] + 
        best_weights_tuple[3] * y_test_probas[3]
    )
    y_ensemble_pred = np.where(y_ensemble_proba >= 0.5, 1, 0)


    # --- 6. Final Evaluation and Result Formatting ---
    ensemble_accuracy = accuracy_score(y_test, y_ensemble_pred)
    ensemble_auc = roc_auc_score(y_test, y_ensemble_proba)
    
    print(f"Analysis Time: {time.time() - start_time:.2f} seconds")
    print(f"Final Ensemble Accuracy: {ensemble_accuracy:.4f}")
    print(f"Final Ensemble AUC: {ensemble_auc:.4f}")

    # Format results for the React frontend
    accuracies = [
        {"model": "Random Forest", "accuracy": float(f"{y_rf_acc:.4f}")},
        {"model": "XGBoost", "accuracy": float(f"{y_xgb_acc:.4f}")},
        {"model": "Autoencoder", "accuracy": float(f"{y_auto_acc:.4f}")},
        {"model": "MLP", "accuracy": float(f"{y_mlp_acc:.4f}")},
        {"model": "Ensemble", "accuracy": float(f"{ensemble_accuracy:.4f}")},
    ]

    best_weights = {
        "rf": float(f"{best_weights_tuple[0]:.2f}"),
        "xgb": float(f"{best_weights_tuple[1]:.2f}"),
        "autoencoder": float(f"{best_weights_tuple[2]:.2f}"),
        "mlp": float(f"{best_weights_tuple[3]:.2f}"),
    }

    return {
        "ensemble_accuracy": float(f"{ensemble_accuracy:.4f}"),
        "ensemble_auc": float(f"{ensemble_auc:.4f}"),
        "accuracies": accuracies,
        "best_weights": best_weights
    }


# --- API Endpoint ---

@app.route('/run-kdd-analysis', methods=['POST'])
def kdd_analysis_endpoint():
    """Endpoint that triggers the ML analysis and returns results as JSON."""
    try:
        # Check if the request is valid
        data = request.get_json(silent=True)
        if not data or data.get('action') != 'run_analysis':
             # The frontend sends: JSON.stringify({ action: 'run_analysis' })
            return jsonify({"error": "Invalid request body or missing 'action': 'run_analysis'"}), 400

        results = run_full_kdd_analysis()
        return jsonify(results)
        
    except RuntimeError as e:
        # Catch specific known errors like file not found
        error_message = str(e)
        return jsonify({"error": f"Analysis Setup Failed: {error_message}"}), 500
        
    except Exception as e:
        # Catch general runtime errors during ML execution
        print(f"An unexpected error occurred during analysis: {e}")
        # Return an error message to the frontend
        return jsonify({"error": "Analysis failed on the server side. Check server console for traceback."}), 500

# --- Run the Flask App ---
if __name__ == '__main__':
    print("Starting KDD IDS Analysis Flask Server...")
    print("Ensure all dependencies (flask, pandas, numpy, sklearn, xgboost, tensorflow) are installed.")
    print("Server running on http://127.0.0.1:5000")
    app.run(debug=False, port=5000)