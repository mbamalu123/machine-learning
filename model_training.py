import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("Global_Mobile_Prices_2025_Extended.csv")

# Keep simple columns
df = df[[
    "brand",
    "ram_gb",
    "storage_gb",
    "battery_mah",
    "5g_support",
    "price_usd"
]]

# Encode brand
le_brand = LabelEncoder()
df["brand"] = le_brand.fit_transform(df["brand"])

# Encode 5g_support (Yes/No)
le_5g = LabelEncoder()
df["5g_support"] = le_5g.fit_transform(df["5g_support"])

# Features and target
X = df.drop("price_usd", axis=1)
y = df["price_usd"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Accuracy
print("Model Accuracy:", model.score(X_test, y_test))

# Save model + encoders
joblib.dump(model, "mobile_price_model.pkl")
joblib.dump(le_brand, "brand_encoder.pkl")
joblib.dump(le_5g, "support5g_encoder.pkl")

print("Training complete!")
