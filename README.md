# Heart Disease Prediction Web Application

A modern web application that uses machine learning to predict heart disease risk based on patient health parameters. Built with Flask backend and responsive HTML/CSS/JavaScript frontend.

## Features

- 🏥 **Advanced ML Model**: Random Forest classifier trained on Cleveland Heart Disease dataset
- 📱 **Responsive Design**: Modern, mobile-friendly user interface
- ⚡ **Real-time Prediction**: Instant risk assessment with confidence scores
- 📊 **Model Statistics**: View model performance metrics and accuracy
- 🔒 **User-friendly Forms**: Intuitive input forms with range sliders and dropdowns
- 🎨 **Beautiful UI**: Gradient backgrounds, smooth animations, and professional styling

## Medical Disclaimer

⚠️ **This application is for educational and informational purposes only.** It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for any health concerns or before making any health-related decisions.

## Installation

1. **Clone the repository** (if applicable) or ensure you have all files in the project directory

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Start the application**:
   ```bash
   python app.py
   ```

2. **Open your browser** and navigate to `http://localhost:5000`

3. **Fill out the health information form** with your medical parameters

4. **Click "Analyze Risk"** to get your heart disease risk assessment

## Input Parameters

The application requires the following health parameters:

- **Age**: Patient's age in years (20-100)
- **Sex**: Biological sex (Male/Female)
- **Chest Pain Type**: Type of chest pain experienced
- **Resting Blood Pressure**: Blood pressure at rest (mm Hg)
- **Serum Cholesterol**: Cholesterol level (mg/dl)
- **Fasting Blood Sugar**: Whether fasting blood sugar > 120 mg/dl
- **Resting ECG**: Electrocardiogram results
- **Maximum Heart Rate**: Highest heart rate achieved during exercise
- **Exercise Induced Angina**: Chest pain during exercise
- **ST Depression**: ST segment depression during exercise
- **Slope**: Slope of the peak exercise ST segment
- **Major Vessels**: Number of major vessels colored by fluoroscopy
- **Thalassemia**: Blood disorder type

## Model Information

- **Algorithm**: Random Forest Classifier with hyperparameter tuning
- **Training Data**: Cleveland Heart Disease Dataset (303 patients)
- **Features**: 13 health parameters + encoded categorical variables
- **Performance**: Cross-validated with stratified k-fold
- **Output**: Risk probability with confidence intervals

## Project Structure

```
heart_disease_project/
├── app.py                 # Flask backend application
├── templates/
│   └── index.html        # Frontend user interface
├── data/
│   └── heart.csv         # Cleveland heart disease dataset
├── requirements.txt       # Python dependencies
├── heart_disease_model.pkl    # Trained model (generated)
├── feature_columns.pkl        # Feature columns (generated)
└── README.md             # This file
```

## API Endpoints

- `GET /`: Main application page
- `POST /predict`: Make heart disease prediction
- `GET /model_info`: Get model performance statistics

## Technologies Used

- **Backend**: Flask (Python web framework)
- **ML**: Scikit-learn (Random Forest, preprocessing)
- **Frontend**: HTML5, CSS3, JavaScript (ES6+)
- **Data**: Pandas, NumPy
- **Styling**: Custom CSS with Font Awesome icons
- **Fonts**: Google Fonts (Poppins)

## Development

The model is trained using the same preprocessing steps as described in the original Jupyter notebook, including:
- Categorical variable encoding
- Feature scaling
- Hyperparameter optimization with GridSearchCV
- Cross-validation for robust evaluation

## Contributing

This is an educational project. For improvements or modifications, please ensure that:
1. Medical accuracy is maintained
2. User privacy is protected
3. Code quality follows best practices
4. Documentation is updated accordingly

## License

This project is for educational purposes. Please refer to the medical disclaimer above.
