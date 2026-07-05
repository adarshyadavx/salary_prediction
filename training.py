import numpy as np
from sklearn.linear_model import LinearRegression
import joblib

# Dummy dataset: Years of Experience vs. Salary
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
y = np.array([40000, 45000, 55000, 60000, 65000, 75000, 80000, 90000, 95000, 110000])

# Train a simple Linear Regression model
model = LinearRegression()
model.fit(X, y)

# Save the trained model to model.pkl
joblib.dump(model, "model.pkl")
print("Model trained and saved as model.pkl successfully.")
