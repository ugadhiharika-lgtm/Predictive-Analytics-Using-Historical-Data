import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# Historical Dataset
data = {
    'Month':[1,2,3,4,5,6,7,8,9,10],
    'Sales':[120,135,150,170,180,195,210,225,240,260]
}

df = pd.DataFrame(data)

# Data Preprocessing
X = df[['Month']]
y = df['Sales']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Future Forecast
future_month = np.array([[11]])
future_sales = model.predict(future_month)

print("Predicted Sales for Month 11:", future_sales[0])

# Model Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# Visualization
plt.scatter(X, y, label="Actual Sales")
plt.plot(X, model.predict(X), color='red', label="Regression Line")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.title("Sales Prediction Using Linear Regression")
plt.legend()
plt.show()
