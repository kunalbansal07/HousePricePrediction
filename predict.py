import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -------------------- Load and Prepare Data -------------------- #
def load_data():
    try:
        df = pd.read_csv("house_data.csv")
        print("✅ Loaded house_data.csv")
    except FileNotFoundError:
        print("❌ CSV file not found!")
        exit()

    # Drop rows with missing target
    df = df.dropna(subset=['SalePrice'])

    # Select relevant features
    features = ['GrLivArea', 'BedroomAbvGr', 'FullBath']
    df = df[features + ['SalePrice']].dropna()

    return df[features], df['SalePrice']

# -------------------- Train Model -------------------- #
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n🔍 Model Evaluation:")
    print(f" - R² Score: {r2_score(y_test, y_pred):.4f}")
    print(f" - Mean Absolute Error: ${mean_absolute_error(y_test, y_pred):,.2f}")
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    print(f" - Root Mean Squared Error: ${rmse:,.2f}")

    return model, X_test, y_test, y_pred

# -------------------- Prediction Function -------------------- #
def predict_house(model):
    try:
        sqft = float(input("🏠 Enter square footage (GrLivArea): "))
        beds = int(input("🛏️  Enter number of bedrooms: "))
        baths = int(input("🛁 Enter number of full bathrooms: "))
        input_data = pd.DataFrame([[sqft, beds, baths]], columns=['GrLivArea', 'BedroomAbvGr', 'FullBath'])
        predicted_price = model.predict(input_data)[0]
        print(f"\n💰 Predicted House Price: ${int(predicted_price):,}")
    except Exception as e:
        print("❌ Invalid input. Please enter valid numbers.")

# -------------------- Plotting -------------------- #
def plot_results(y_test, y_pred):
    errors = y_test - y_pred
    plt.figure(figsize=(8, 5))
    plt.hist(errors, bins=30, color='skyblue', edgecolor='black')
    plt.title("Prediction Error Distribution")
    plt.xlabel("Error ($)")
    plt.ylabel("Number of Houses")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# -------------------- Main -------------------- #
def main():
    X, y = load_data()
    model, X_test, y_test, y_pred = train_model(X, y)
    predict_house(model)
    plot_results(y_test, y_pred)

if __name__ == "__main__":
    main()
    
    