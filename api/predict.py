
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


def predict(data):
    input_data = pd.DataFrame(
        [[
            int(data["age"]),
            data["sex"],
            int(data["blood_pressure"]),
            int(data["cholesterol"]),
            float(data["bmi"]),
            data["smoker"],
            data["diabetes"],
            int(data["physical_activity"]),
            data["family_history"],
            int(data["stress_level"])
        ]],
        columns=FEATURES
    )

    prediction = int(model.predict(input_data)[0])

    return {
        "prediction": "Heart Disease: Yes" if prediction == 1
                      else "Heart Disease: No",
        "class": prediction
    }


class handler(BaseHTTPRequestHandler):

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(length))

            result = predict(data)

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

        except Exception as error:
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "error": str(error)
            }).encode())
