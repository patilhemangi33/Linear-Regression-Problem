import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).with_name("linear.pkl"), "rb") as f:
    model = pickle.load(f)

# ---------------------------------------------------------------------------
# CHECK THESE against your training notebook. The pickle does not store them.
# Defaults assume sklearn's LabelEncoder (alphabetical order, starting at 0).
# ---------------------------------------------------------------------------
FUEL = {"CNG": 0, "Diesel": 1, "LPG": 2, "Petrol": 3}
TRANSMISSION = {"Automatic": 0, "Manual": 1}
OWNER = {"First": 0, "Fourth & Above": 1, "Second": 2, "Third": 3}
# Fill in to get a dropdown, e.g. {"Audi": 0, "BMW": 1}. Empty = enter the code.
BRANDS = {}

SELECTS = [
    ("Fuel_Type", "Fuel type", FUEL),
    ("Transmission", "Transmission", TRANSMISSION),
    ("Owner_Type", "Owner", OWNER),
]
if BRANDS:
    SELECTS.insert(0, ("Brand", "Brand", BRANDS))

# name, label, min, max, step, placeholder
NUMBERS = [
    ("Year", "Year of manufacture", 1990, 2026, 1, "2016"),
    ("Kilometers_Driven", "Kilometres driven", 0, 1000000, 1, "45000"),
    ("Mileage", "Mileage (kmpl)", 0, 50, "any", "18.5"),
    ("Engine", "Engine (CC)", 500, 7000, "any", "1197"),
    ("Power", "Power (bhp)", 20, 700, "any", "82"),
    ("Seats", "Seats", 2, 10, 1, "5"),
]
if not BRANDS:
    NUMBERS.insert(0, ("Brand", "Brand code", 0, 500, 1, "10"))

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Used Car Price Predictor</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; min-height: 100vh; padding: 32px 16px;
         font-family: system-ui, "Segoe UI", sans-serif; color: #102a43;
         background: linear-gradient(135deg, #0f2027, #203a43 50%, #2c7a7b); }
  main { max-width: 760px; margin: auto; background: #fff; border-radius: 20px;
         overflow: hidden; box-shadow: 0 20px 50px rgba(0,0,0,.35); }
  header { background: #134e4a; color: #fff; padding: 28px 32px;
           border-bottom: 5px solid #f59e0b; }
  h1 { margin: 0 0 6px; font-size: 1.7rem; }
  header p { margin: 0; color: #ccfbf1; }
  form { padding: 28px 32px; display: grid; gap: 18px;
         grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }
  label { display: block; font-size: .85rem; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 12px; font-size: 1rem; color: inherit;
         border: 1.5px solid #cbd5e1; border-radius: 10px; background: #f8fafc; }
  input:focus, select:focus { outline: 3px solid #99f6e4; border-color: #0d9488; }
  button { grid-column: 1 / -1; padding: 15px; border: 0; border-radius: 10px;
         background: #f59e0b; color: #1f2937; font-size: 1.05rem;
         font-weight: 700; cursor: pointer; }
  button:hover { background: #d97706; }
  .box { margin: 0 32px 28px; padding: 20px; border-radius: 12px; text-align: center; }
  .ok { background: #ecfdf5; border: 2px solid #10b981; }
  .ok strong { display: block; font-size: 2rem; color: #065f46; }
  .bad { background: #fff7ed; border: 2px solid #f97316; color: #9a3412; }
</style>
</head>
<body>
<main>
  <header>
    <h1>&#128663; Used Car Price Predictor</h1>
    <p>Enter the car details to get an estimated price.</p>
  </header>
  <form method="post" action="/#result">
    {% for name, label, options in selects %}
    <div>
      <label for="{{ name }}">{{ label }}</label>
      <select id="{{ name }}" name="{{ name }}" required>
        {% for option in options %}
        <option {% if values.get(name) == option %}selected{% endif %}>{{ option }}</option>
        {% endfor %}
      </select>
    </div>
    {% endfor %}
    {% for name, label, low, high, step, hint in numbers %}
    <div>
      <label for="{{ name }}">{{ label }}</label>
      <input type="number" id="{{ name }}" name="{{ name }}" min="{{ low }}"
             max="{{ high }}" step="{{ step }}" placeholder="e.g. {{ hint }}"
             value="{{ values.get(name, '') }}" required>
    </div>
    {% endfor %}
    <button type="submit">Predict price</button>
  </form>
  <div id="result">
    {% if price is not none %}
    <div class="box ok">Estimated price<strong>&#8377; {{ "{:,.0f}".format(price) }}</strong></div>
    {% endif %}
    {% if error %}<div class="box bad">{{ error }}</div>{% endif %}
  </div>
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    price = error = None
    if request.method == "POST":
        try:
            row = {n: float(request.form[n]) for n, *_ in NUMBERS}
            for name, _, options in SELECTS:
                row[name] = options[request.form[name]]
            # In the trained model the "Model" column mirrors Transmission
            # (identical coefficients), so feed it the same value.
            row["Model"] = row["Transmission"]
            X = pd.DataFrame([row])[list(model.feature_names_in_)]
            result = float(model.predict(X)[0])
            if result > 0:
                price = result
            else:
                error = ("The model cannot give a sensible price for these "
                         "details. Try values closer to your training data.")
        except (KeyError, ValueError):
            error = "Please fill in every field with a valid value."
    return render_template_string(PAGE, selects=SELECTS, numbers=NUMBERS,
                                  values=request.form, price=price, error=error)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))