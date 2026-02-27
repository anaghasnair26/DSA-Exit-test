import pickle
import numpy as np
from flask import Flask, render_template, request

# Create Flask app
app = Flask(__name__)

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Home route
@app.route('/')
def home():
    return render_template("index.html")

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user input
        danceability = float(request.form['danceability'])
        energy = float(request.form['energy'])
        tempo = float(request.form['tempo'])

        # Scale tempo (since scaler was trained on tempo)
        tempo_scaled = scaler.transform([[tempo]])

        # Combine features (adjust order SAME as training)
        input_features = np.array([[danceability, energy, tempo_scaled[0][0]]])

        # Predict
        prediction = model.predict(input_features)

        return render_template(
            "index.html",
            prediction_text=f"Predicted Points: {prediction[0]:.2f}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )

# Run app
if __name__ == "__main__":
    app.run(debug=True)