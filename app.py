from flask import Flask, render_template, request , jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
model = joblib.load('Soil_model.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get user input from HTML form 
    # PH,	EC	,Organinc, Carbon	,PHOSPHOROUS
    #	,POTASH,	CALCIUM_CARBONATE	,FERROUS,	MANAGESE,	ZINK	,COPPER
    PH = float(request.form['PH'])
    EC = float(request.form['EC'])
    Organinc_Carbon = float(request.form['Organinc_Carbon'])
    PHOSPHOROUS = float(request.form['PHOSPHOROUS'])
    POTASH = float(request.form['POTASH'])
    CALCIUM_CARBONATE = float(request.form['CALCIUM_CARBONATE'])
    FERROUS = float(request.form['FERROUS'])
    MANAGESE = float(request.form['MANAGESE'])
    ZINK = float(request.form['ZINK'])
    COPPER = float(request.form['COPPER'])
    
    # Predict Total Rating Value
    prediction = model.predict([[PH,EC,Organinc_Carbon,PHOSPHOROUS,POTASH,CALCIUM_CARBONATE,FERROUS,MANAGESE,ZINK,COPPER]])
    print(prediction)
    return render_template('index.html', prediction_text=f'Predicted Total Rating Value: {prediction}')

if __name__ == '__main__':
    app.run(debug=True)
