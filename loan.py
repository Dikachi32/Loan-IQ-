from flask import Flask, render_template, request, redirect
import joblib
import numpy as np

app = Flask(__name__)

# Load your trained Logistic Regression model
model = joblib.load("loan_model.pkl")

@app.route("/", methods=['GET', 'POST'])
def predict():
    prediction_text = None

    if request.method == "POST":
        # 1. Capture the 8 inputs from your HTML form 'name' attributes
        dependents = request.form.get("Dependents")
        self_employed = request.form.get("Self_Employed")
        applicant_income = request.form.get("ApplicantIncome")
        coapplicant_income = request.form.get("CoapplicantIncome")
        loan_amount = request.form.get("LoanAmount")
        loan_term = request.form.get("Loan_Amount_Term")
        credit_history = request.form.get("Credit_History")
        property_area = request.form.get("Property_Area")

        # 2. Check if any field is empty
        if not all([dependents, self_employed, applicant_income, coapplicant_income, 
                    loan_amount, loan_term, credit_history, property_area]):
            return redirect("/")

        try:
            # 3. Convert inputs to float/int for the model
            feature_list = [
                int(dependents),
                int(self_employed),
                float(applicant_income),
                float(coapplicant_income),
                float(loan_amount),
                float(loan_term),
                int(credit_history),
                int(property_area)
            ]
        except ValueError:
            return render_template("loan_model.html", prediction_text="Invalid input data")

        # 4. Format data for prediction
        our_data = [np.array(feature_list)]
        
        # 5. Predict (0 = Rejected, 1 = Approved)
        prediction = model.predict(our_data)[0]
        
        if prediction == 1:
            prediction_text = "Congratulations! Your Loan is Approved."
        else:
            prediction_text = "Sorry, your Loan application was Rejected."

    return render_template("loan_model.html", prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0')
