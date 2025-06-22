from flask import Flask, render_template, request
import pickle
import numpy as np

# Load the pre-trained model
filename = 'diabetes-prediction-rfc-model.pkl'
classifier = pickle.load(open(filename, 'rb'))

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Get form data and convert to appropriate data types
            preg = int(request.form['pregnancies'])
            glucose = int(request.form['glucose'])
            bp = int(request.form['bloodpressure'])
            st = int(request.form['skinthickness'])

            # Convert insulin to float (since insulin could be a float value)
            insulin = float(request.form['insulin'])

            # Convert other fields
            bmi = float(request.form['bmi'])
            dpf = float(request.form['dpf'])
            age = int(request.form['age'])

            # Prepare data for prediction
            data = np.array([[preg, glucose, bp, st, insulin, bmi, dpf, age]])

            # Get prediction from the classifier
            my_prediction = classifier.predict(data)

            # Medicine and lifestyle recommendations based on prediction
            if my_prediction == 1:
                # Diabetes detected (positive prediction)
                recommendation = {
                    "medicine": "You may need to start medication like Metformin or Insulin therapy. Please consult your doctor for a prescription.",
                    "lifestyle": "It's important to monitor your blood glucose levels regularly, follow a healthy diet, exercise, and maintain a healthy weight."
                }
            else:
                # No diabetes detected (negative prediction)
                recommendation = {
                    "medicine": "Currently, no medication is required. Maintain a healthy lifestyle.",
                    "lifestyle": "It is recommended to adopt a balanced diet, exercise regularly, and monitor your health. Preventive care is important to reduce the risk of diabetes."
                }

            # Render result page with prediction and recommendations
            return render_template('result.html', prediction=my_prediction, recommendation=recommendation)

        except ValueError as e:
            # In case of any invalid data conversion, return an error message
            return f"Error: {e}. Please make sure all fields are correctly filled."

if __name__ == '__main__':
    app.run(debug=True)
