import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from joblib import dump


def generate_car_data(n_samples=1000):
    """
    Generate synthetic car data using Metric System (km, km/h).
    Features: Year, Mileage (km), Max Speed (km/h), Horsepower (HP).
    """
    np.random.seed(42)

    years = np.random.randint(2010, 2026, n_samples)
    mileage = np.random.randint(0, 300, n_samples)  # in thousands of km
    hp = np.random.randint(80, 450, n_samples)
    top_speed = np.random.randint(160, 320, n_samples)  # km/h

    # Logic: High top speed and HP increase value, mileage and age decrease it
    base_price = 20000
    age_impact = (2025 - years) * 1100
    mileage_impact = mileage * 60
    speed_impact = (top_speed - 180) * 150  # Faster cars are more expensive
    hp_impact = (hp - 100) * 50

    noise = np.random.normal(0, 2000, n_samples)

    prices = base_price - age_impact - mileage_impact + speed_impact + hp_impact + noise
    prices = np.maximum(prices, 1200)  # Minimum price $1200

    X = pd.DataFrame({
        'year': years,
        'mileage': mileage,
        'top_speed': top_speed,
        'hp': hp
    })
    y = prices

    return X, y


X, y = generate_car_data()
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Training a more robust model for 4 features
model = RandomForestRegressor(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

dump(model, "car_price_model.joblib")
print("Model trained with Metric Units (km, km/h) and saved!")