from flask import Flask,request,jsonify,render_template,redirect
import joblib

app = Flask(__name__)

@app.route("/",methods=["GET"])
def index():
    return render_template("index.html")   

@app.route("/predict",methods=["POST"])
def predict():
    experience = float(request.form["experience"])
    model = joblib.load("model.pkl")
    prediction = model.predict([[experience]])
    return render_template("index.html",prediction_text="The prediction of salary for the experience of {}".format(experience,prediction[0]))

if __name__ == "__main__":
    app.run(host = "0.0.0.0",port=5000,debug=True)

    

