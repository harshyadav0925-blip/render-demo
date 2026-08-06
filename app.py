import numpy as np
import pandas as pd
import pickle
from flask import Flask,request,jsonify,render_template

# Load the trained model
model_path = 'final_model.pkl'
with open(model_path, 'rb') as file:
    model = pickle.load(file)

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Extract data from form
    final_features = pd.DataFrame({
    "Sex": [request.form["Sex"]],
    "Age": [float(request.form["Age"])],
    "Parch": [request.form["Parch"]],
    "Fare": [float(request.form["Fare"])],
    "Embarked": [request.form["Embarked"]]
})
    
    # Make prediction
    prediction = model.predict(final_features)
    output = 'Survived' if prediction[0] == 1 else 'Not Survived'

    return render_template('index.html', prediction_text='Prediction: {}'.format(output))

if __name__ == "__main__":
    app.run(debug=True)