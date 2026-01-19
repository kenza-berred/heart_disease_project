from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

app = Flask(__name__)

# Global variables for model and data
model = None
feature_columns = None

def load_and_prepare_data():
    """Load data and prepare features as done in the notebook"""
    df = pd.read_csv('data/heart.csv')

    # Define the continuous features
    continuous_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

    # Identify the features to be converted to object data type
    features_to_convert = [feature for feature in df.columns if feature not in continuous_features]

    # Convert the identified features to object data type
    df[features_to_convert] = df[features_to_convert].astype('object')

    # Implementing encoding on the specified categorical features
    df_encoded = pd.get_dummies(df, columns=['cp', 'restecg', 'thal'], drop_first=True)

    # Convert the rest of the categorical variables that don't need one-hot encoding to integer data type
    features_to_convert_int = ['sex', 'fbs', 'exang', 'slope', 'ca', 'target']
    for feature in features_to_convert_int:
        df_encoded[feature] = df_encoded[feature].astype(int)

    return df_encoded

def train_model():
    """Train the model as done in the notebook"""
    global model, feature_columns

    if model is not None:
        return model

    df_encoded = load_and_prepare_data()

    X = df_encoded.drop('target', axis=1)
    y = df_encoded['target']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

    # Use RandomForest as it performed better in the notebook
    rf_base = RandomForestClassifier(random_state=0)

    param_grid_rf = {
        'n_estimators': [10, 30, 50, 70, 100],
        'criterion': ['gini', 'entropy'],
        'max_depth': [2, 3, 4],
        'min_samples_split': [2, 3, 4, 5],
        'min_samples_leaf': [1, 2, 3],
        'bootstrap': [True, False]
    }

    # Create the cross-validation object
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)

    # Create the GridSearchCV object
    rf_grid = GridSearchCV(rf_base, param_grid_rf, cv=cv, scoring='recall', n_jobs=-1)

    # Fit the GridSearchCV object to the training data
    rf_grid.fit(X_train, y_train)

    model = rf_grid.best_estimator_
    feature_columns = X.columns.tolist()

    # Save model for future use
    joblib.dump(model, 'heart_disease_model.pkl')
    joblib.dump(feature_columns, 'feature_columns.pkl')

    return model

def prepare_input_data(form_data):
    """Prepare user input data for prediction"""
    # Create a dataframe with single row
    input_data = pd.DataFrame([{
        'age': float(form_data['age']),
        'sex': int(form_data['sex']),
        'cp': int(form_data['cp']),
        'trestbps': float(form_data['trestbps']),
        'chol': float(form_data['chol']),
        'fbs': int(form_data['fbs']),
        'restecg': int(form_data['restecg']),
        'thalach': float(form_data['thalach']),
        'exang': int(form_data['exang']),
        'oldpeak': float(form_data['oldpeak']),
        'slope': int(form_data['slope']),
        'ca': int(form_data['ca']),
        'thal': int(form_data['thal'])
    }])

    # Apply the same preprocessing as in the notebook
    input_encoded = pd.get_dummies(input_data, columns=['cp', 'restecg', 'thal'], drop_first=True)

    # Ensure all expected columns are present (add missing columns with 0)
    for col in feature_columns:
        if col not in input_encoded.columns:
            input_encoded[col] = 0

    # Reorder columns to match training data
    input_encoded = input_encoded[feature_columns]

    return input_encoded

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Train model if not already trained
        global model, feature_columns
        if model is None:
            model = train_model()
        if feature_columns is None:
            feature_columns = joblib.load('feature_columns.pkl')

        # Get form data
        form_data = request.form.to_dict()

        # Prepare input data
        input_data = prepare_input_data(form_data)

        # Make prediction
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]

        # Calculate risk level
        risk_percentage = prediction_proba[1] * 100

        if risk_percentage >= 70:
            risk_level = "High Risk"
            risk_color = "red"
            recommendation = "Please consult a healthcare professional immediately for a comprehensive evaluation."
        elif risk_percentage >= 40:
            risk_level = "Moderate Risk"
            risk_color = "orange"
            recommendation = "Consider consulting a healthcare professional and monitoring your health closely."
        else:
            risk_level = "Low Risk"
            risk_color = "green"
            recommendation = "Maintain a healthy lifestyle with regular check-ups."

        result = {
            'prediction': int(prediction),
            'risk_level': risk_level,
            'risk_percentage': round(risk_percentage, 1),
            'risk_color': risk_color,
            'recommendation': recommendation,
            'confidence': round(max(prediction_proba) * 100, 1)
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/model_info')
def model_info():
    """Return model performance information"""
    try:
        # Load test data and evaluate model
        df_encoded = load_and_prepare_data()
        X = df_encoded.drop('target', axis=1)
        y = df_encoded['target']

        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)

        if model is None:
            model = train_model()

        y_pred = model.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)

        info = {
            'accuracy': round(accuracy * 100, 1),
            'precision_0': round(report['0']['precision'] * 100, 1),
            'precision_1': round(report['1']['precision'] * 100, 1),
            'recall_0': round(report['0']['recall'] * 100, 1),
            'recall_1': round(report['1']['recall'] * 100, 1),
            'f1_0': round(report['0']['f1-score'] * 100, 1),
            'f1_1': round(report['1']['f1-score'] * 100, 1),
            'dataset_size': len(df_encoded),
            'features_count': len(X.columns)
        }

        return jsonify(info)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Train model on startup
    print("Training model...")
    train_model()
    print("Model trained successfully!")

    app.run(debug=True, port=5000)
