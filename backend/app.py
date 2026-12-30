from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

# --------------------------------
# Flask Application Configuration
# --------------------------------

app = Flask(
    __name__,
    template_folder="../frontend/templates",
    static_folder="../frontend/static"
)

# --------------------------------
# Model File Paths
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# --------------------------------
# Load Trained ML Models
# --------------------------------

knn_model = joblib.load(
    os.path.join(MODEL_DIR, "knn.joblib")
)

svm_model = joblib.load(
    os.path.join(MODEL_DIR, "svm.joblib")
)

tree_model = joblib.load(
    os.path.join(MODEL_DIR, "decision_tree.joblib")
)

print("All three ML models loaded successfully!")


# --------------------------------
# Home Page
# --------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------
# Customer Churn Prediction
# --------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:
        customer = {
            "State": request.form["State"].strip().upper(),
            "Account length": int(request.form["Account length"]),
            "Area code": int(request.form["Area code"]),
            "International plan": request.form["International plan"],
            "Voice mail plan": request.form["Voice mail plan"],
            "Number vmail messages": int(request.form["Number vmail messages"]),
            "Total day minutes": float(request.form["Total day minutes"]),
            "Total day calls": int(request.form["Total day calls"]),
            "Total day charge": float(request.form["Total day charge"]),
            "Total eve minutes": float(request.form["Total eve minutes"]),
            "Total eve calls": int(request.form["Total eve calls"]),
            "Total eve charge": float(request.form["Total eve charge"]),
            "Total night minutes": float(request.form["Total night minutes"]),
            "Total night calls": int(request.form["Total night calls"]),
            "Total night charge": float(request.form["Total night charge"]),
            "Total intl minutes": float(request.form["Total intl minutes"]),
            "Total intl calls": int(request.form["Total intl calls"]),
            "Total intl charge": float(request.form["Total intl charge"]),
            "Customer service calls": int(request.form["Customer service calls"])
        }

        # Convert input into DataFrame
        input_data = pd.DataFrame([customer])

        # Predictions from all three models
        predictions = {
            "KNN": knn_model.predict(input_data)[0],
            "SVM": svm_model.predict(input_data)[0],
            "Decision Tree": tree_model.predict(input_data)[0]
        }

        # Convert prediction values into labels
        results = {}

        for model_name, prediction in predictions.items():
            results[model_name] = (
                "Churn" if prediction == 1 else "Stay"
            )

        return render_template(
            "index.html",
            results=results,
            customer=customer
        )

    except Exception as e:

        return render_template(
            "index.html",
            error=str(e)
        )


# --------------------------------
# Run Flask Application
# --------------------------------

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )