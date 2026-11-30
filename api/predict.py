
import json
import os
import joblib
import pandas as pd
from http.server import BaseHTTPRequestHandler

MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "hospital_heart_disease_model.pkl"
)

model = joblib.load(MODEL_PATH)

FEATURES = [
    "age",
    "sex",
    "blood_pressure",
    "cholesterol",
    "bmi",
    "smoker",
    "diabetes",
    "physical_activity",
    "family_history",
    "stress_level"
]


class handler(BaseHTTPRequestHandler):

    def do_POST(self):
        try:
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)
            data = json.loads(body)

            for feature in FEATURES:
                if feature not in data:
                    raise ValueError(f"Missing field: {feature}")

                            input_data = pd.DataFrame(
                    [[data[feature] for feature in FEATURES]],
                    columns=FEATURES
                )

input_data["physical_activity"] = input_data["physical_activity"].astype(int)
input_data["stress_level"] = input_data["stress_level"].astype(int)

            prediction = int(model.predict(input_data)[0])

            result = (
                "Heart Disease: Yes"
                if prediction == 1
                else "Heart Disease: No"
            )

            response = json.dumps({
                "prediction": result,
                "class": prediction
            })

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(response.encode())

        except Exception as error:
            response = json.dumps({
                "error": str(error)
            })

            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(response.encode())
