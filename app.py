from flask import Flask,request,render_template
import pickle
import numpy as np


app=Flask(__name__) 

#dataset load
with open("mca2.pkl",'rb') as model_file:
	ml_model=pickle.load(model_file)

#index path k call korar route
@app.route("/")
def index():
	return render_template('index.html')


@app.route("/process",methods=['POST'])
def pro():
	if request.method=='POST':
		features=[
		float(request.form['Pregnancies']),
		float(request.form['Glucose']),
		float(request.form['BloodPressure']),
		float(request.form['SkinThickness']),
		float(request.form['Insulin']),
		float(request.form['BMI']),
		float(request.form['DiabetesPedigreeFunction']),
		float(request.form['Age'])
		
		]

		input_data=np.array(features).reshape(1,-1)  #normalize korlam,ja date thakuk na keno seta 1 theke -1 range er modhhe asbe
		result=ml_model.predict(input_data)[0]
		diabetess="Yes Diabetes" if result==1 else "No Diabetes"
		print("predicted outcome=",diabetess)
		return render_template("myresult.html",prediction=diabetess)






if __name__=='__main__':
	app.run(debug=True)