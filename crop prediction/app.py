from flask import Flask, request, render_template
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Initialize the Flask app
app = Flask(__name__)

# Load the pre-trained model, scaler, and label encoder
model = joblib.load('svm_crop_recommendation_model.pkl')  # Load the SVM model
scaler = joblib.load('scaler.pkl')  # Load the scaler used for input normalization
label_encoder = joblib.load('label_encoder.pkl')  # Load the label encoder used during training

# Define the route for the home page (GET request: form is cleared on page refresh)
@app.route('/')
def home():
    # No pre-filled values on page load or refresh
    return render_template('index.html', 
                           prediction_text="", 
                           N="", P="", K="", 
                           temperature="", humidity="", 
                           ph="", rainfall="")

# Define the route for predicting the crop (POST request: retain form values after submission)
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from the form
        N = float(request.form['N'])
        P = float(request.form['P'])
        K = float(request.form['K'])
        temperature = float(request.form['temperature'])
        humidity = float(request.form['humidity'])
        ph = float(request.form['ph'])
        rainfall = float(request.form['rainfall'])

        # Input as a 2D array (since model expects a batch of inputs)
        input_data = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

        # Scale the input data using the same scaler used for training
        input_data_scaled = scaler.transform(input_data)

        # Predict using the SVM model
        prediction = model.predict(input_data_scaled)

        # Transform prediction back to original crop label
        predicted_crop = label_encoder.inverse_transform(prediction)

        # Return form values and prediction result back to the page
        return render_template('index.html', 
                               prediction_text=f'{predicted_crop[0]}',
                               N=N, P=P, K=K, 
                               temperature=temperature, 
                               humidity=humidity, ph=ph, 
                               rainfall=rainfall)

    except Exception as e:
        return render_template('index.html', 
                               prediction_text=f'Error: {str(e)}',
                               N=request.form['N'], P=request.form['P'], 
                               K=request.form['K'], temperature=request.form['temperature'], 
                               humidity=request.form['humidity'], ph=request.form['ph'], 
                               rainfall=request.form['rainfall'])

# Run the app
if __name__ == '__main__':
    app.run(debug=True)
