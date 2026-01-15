from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

app = Flask(__name__, template_folder="templates")

# ============ LOAD DATASET ============
CSV_PATH = "Carbon_Emission_Replaced_Column.csv"
try:
    df = pd.read_csv(CSV_PATH)
    TARGET = "CarbonEmission"
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols)
    ])

    model = Pipeline([
        ("prep", preprocessor),
        ("rf", RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    model.fit(X, y)
    print("✅ Model trained using dataset")

except Exception as e:
    print(f"⚠️ Error loading data/model: {e}")
    model = None 

# ============ ROUTE ============
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    tips = []
    scope_values = [35, 25, 40]

    if request.method == "POST":
        try:
            data = request.form

            # ==========================================
            # 1. VALIDATION: CHECK COMPULSORY FIELDS
            # ==========================================
            # We map the HTML 'name' to a readable label for the error message
            required_fields = {
                "grocery_annual": "Annual Grocery Bill",
                "vehicle_dist": "Vehicle Distance",
                "tv_pc": "TV/PC Daily Hours",
                "waste_count": "Waste Bag Count",
                "clothes_annual": "Annual Clothing"
            }

            missing_fields = []
            for field_key, field_label in required_fields.items():
                val = data.get(field_key)
                # Check if value is None or empty string
                if val is None or val.strip() == "":
                    missing_fields.append(field_label)

            if missing_fields:
                # STOP CALCULATION HERE
                tips = [f"⚠️ Calculation stopped. Please fill in: {', '.join(missing_fields)}"]
                return render_template("index.html", prediction=None, tips=tips, scope_values=scope_values)

            # ==========================================
            # 2. PROCESS INPUTS (If validation passes)
            # ==========================================
            
            # Convert Annual to Monthly
            grocery_monthly = float(data.get("grocery_annual")) / 12
            clothes_monthly = float(data.get("clothes_annual")) / 12
            
            # Vehicle Logic
            vehicle_type = data.get("vehicle_type", "fuel_car")
            raw_distance = float(data.get("vehicle_dist"))

            if vehicle_type in ['bicycle', 'walk']:
                final_distance = 0
            elif vehicle_type == 'electric':
                final_distance = raw_distance * 0.2
            elif vehicle_type == 'hybrid':
                final_distance = raw_distance * 0.6
            else:
                final_distance = raw_distance

            # Build Input Dictionary
            user_input = {
                "Monthly Grocery Bill": grocery_monthly,
                "Vehicle Monthly Distance Km": final_distance,
                "How Long TV PC Daily Hour": float(data.get("tv_pc")),
                "How Many New Clothes Monthly": clothes_monthly, 
                "Waste Bag Weekly Count": float(data.get("waste_count")),
                
                # Optional/Demographic fields (Defaults used if empty)
                "Sex": data.get("sex", "Male").lower(),
                "Diet": data.get("diet", "omnivore").split()[0].lower(),
                "Body Type": data.get("body_type", "normal").lower(),
                "Social Activity": data.get("social", "often").lower(),
                "How Often Shower": data.get("shower", "daily").lower(),
                "Heating": data.get("fuel_type", "Coal") if vehicle_type not in ['bicycle', 'walk'] else "Electricity"
            }

            # Fill missing columns for Model
            final_input = {}
            if model: 
                for col in X.columns:
                    if col in user_input:
                        final_input[col] = user_input[col]
                    else:
                        final_input[col] = X[col].mode()[0]
            
            df_input = pd.DataFrame([final_input])

            # Prediction
            if model:
                pred = model.predict(df_input)[0]
                pred = int(round(pred))
                
                # Heuristic adjustment for Bicycle
                if vehicle_type == 'bicycle' and pred > 2000:
                    pred = int(pred * 0.8)

                prediction = f"{pred:,}"

                # Scopes
                scope_values = [int(pred * 0.35), int(pred * 0.25), int(pred * 0.40)]

                # Tips
                if vehicle_type in ['fuel_car', 'fuel_bike'] and final_distance > 300:
                    tips.append("Consider switching to a Hybrid or Electric Vehicle.")
                if vehicle_type == 'electric':
                    tips.append("Great job driving an EV! Ensure you charge with renewable energy.")
                if grocery_monthly > 1500:
                    tips.append("Buy locally produced food to cut transport emissions.")
                
                if not tips:
                    tips.append("Your lifestyle is highly eco-friendly! 🌱")

        except ValueError:
             tips = ["⚠️ Error: Please ensure all numeric fields contain valid numbers."]
        except Exception as e:
            print(e)
            tips = ["⚠️ An unexpected error occurred."]

    return render_template(
        "index.html",
        prediction=prediction,
        tips=tips,
        scope_values=scope_values
    )

if __name__ == "__main__":
    app.run(debug=True, port=5001)