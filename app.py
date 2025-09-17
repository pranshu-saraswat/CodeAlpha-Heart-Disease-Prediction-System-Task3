from flask import Flask, render_template, request
import joblib
import numpy as np

# Initialize the Flask application
app = Flask(__name__)

# Load the trained machine learning model
model = joblib.load('heart_disease_model.pkl')

# Define default values for on-the-fly imputation.
# These are the modes from the original dataset.
default_values = {
    'age': 54.0, 'sex': 1.0, 'cp': 4.0, 'trestbps': 120.0, 'chol': 197.0,
    'fbs': 0.0, 'restecg': 0.0, 'thalach': 162.0, 'exang': 0.0,
    'oldpeak': 0.0, 'slope': 1.0, 'ca': 0.0, 'thal': 3.0
}

# Define the route for the home page
@app.route('/')
def home():
    return render_template('index.html', prediction_text=None)

# Define the route for the prediction
@app.route('/predict', methods=['POST'])
def predict():
    # Get form data and use a dictionary comprehension to build the input
    features = {key: float(value) if value else None for key, value in request.form.items()}

    # Use a list to hold the final features in the correct order
    final_features_list = []
    
    # Iterate through the original feature order and fill in values.
    # If the user provided a value, use it. Otherwise, use the default mode.
    original_features_order = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    
    for feature_name in original_features_order:
        if features.get(feature_name) is not None:
            final_features_list.append(features[feature_name])
        else:
            final_features_list.append(default_values[feature_name])

    # Convert the list to a NumPy array for the model
    final_features = np.array(final_features_list).reshape(1, -1)
    
    # Make the prediction
    prediction = model.predict(final_features)
    
    # Determine the output message and style based on the prediction
    if prediction[0] == 1:
        output = "Patient has a high chance of having Heart Disease."
        result_class = "danger"
    else:
        output = "Patient does not have a high chance of having Heart Disease."
        result_class = "success"
        
    return render_template('index.html', prediction_text=output, result_class=result_class)

# Run the app
if __name__ == '__main__':
    app.run(debug=True)