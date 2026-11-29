# Ex.No: 6 HOLT WINTERS METHOD

## Date: 29.11.2026

## Dataset: canteen_shop_data 

 
## AIM:

To implement the Holt-Winters Exponential Smoothing method in Python for time series forecasting by analyzing trend and seasonal patterns in historical data and predicting future values.

## software required:

 google colab

## ALGORITHM:

You import the necessary libraries

You load a CSV file containing daily sales data into a DataFrame, parse the 'date' column as datetime, and perform some initial data exploration

You group the data by date and resample it to a monthly frequency (beginning of the month

You plot the time series data

You import the necessary 'statsmodels' libraries for time series analysis

You decompose the time series data into its additive components and plot them:

You calculate the root mean squared error (RMSE) to evaluate the model's performance

You calculate the mean and standard deviation of the entire sales dataset, then fit a Holt- Winters model to the entire dataset and make future predictions

You plot the original sales data and the predictions

## PROGRAM
### DEVELOPED BY : DIVYA PRIYA S
### REGISTER NO: 212225240037
```
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler

# 1. Load the canteen dataset
file_path = "canteen_shop_data.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(
        f"Could not find the dataset at {file_path}. "
        "Please make sure the dataset is uploaded."
    )

data = pd.read_csv(file_path)

print("Dataset loaded successfully!")
display(data.head())

# 2. Convert Date column to datetime
data['Date'] = pd.to_datetime(data['Date'])

# Group data by Date and calculate total Quantity
data_daily = data.groupby('Date')['Quantity'].sum()

# Make sure the dates are in proper order
data_daily = data_daily.sort_index()

# Set daily frequency
data_daily = data_daily.asfreq('D')

# Fill missing dates using interpolation
data_daily = data_daily.interpolate()

print("\nDaily Quantity Data:")
display(data_daily.head())

# Plot daily quantity
plt.figure(figsize=(10, 4))
data_daily.plot()

plt.title('Daily Canteen Quantity')
plt.xlabel('Date')
plt.ylabel('Quantity')
plt.grid(True)
plt.show()

# 3. Scale the data
scaler = MinMaxScaler()

scaled_data = pd.Series(
    scaler.fit_transform(
        data_daily.values.reshape(-1, 1)
    ).flatten(),
    index=data_daily.index
)

# Plot scaled data
plt.figure(figsize=(10, 4))
scaled_data.plot()

plt.title('Scaled Canteen Quantity Data')
plt.xlabel('Date')
plt.ylabel('Scaled Quantity')
plt.grid(True)
plt.show()

# 4. Split train and test data
train_size = int(len(scaled_data) * 0.8)

train_data = scaled_data[:train_size]
test_data = scaled_data[train_size:]

# Create Holt-Winters model
# Dataset is small, so we use trend without seasonal component
model_add = ExponentialSmoothing(
    train_data,
    trend='add',
    seasonal=None
).fit()

# Predict test data
test_predictions_add = model_add.forecast(
    steps=len(test_data)
)

# Visual evaluation
fig, ax = plt.subplots(figsize=(10, 4))

train_data.plot(
    ax=ax,
    label='Train Data'
)

test_predictions_add.plot(
    ax=ax,
    label='Test Predictions'
)

test_data.plot(
    ax=ax,
    label='Test Data'
)

ax.legend()
ax.set_title('Visual Evaluation - Canteen Quantity')
ax.set_xlabel('Date')
ax.set_ylabel('Scaled Quantity')

plt.grid(True)
plt.show()

# 5. Model performance evaluation
rmse = np.sqrt(
    mean_squared_error(
        test_data,
        test_predictions_add
    )
)

print(f"RMSE: {rmse}")
print(f"Standard deviation: {np.sqrt(scaled_data.var())}")
print(f"Mean: {scaled_data.mean()}")

# 6. Create final model using all scaled data
final_model = ExponentialSmoothing(
    scaled_data,
    trend='add',
    seasonal=None
).fit()

# Predict future quantity for next 10 days
final_predictions = final_model.forecast(
    steps=10
)

# 7. Convert predictions back to original Quantity scale
final_predictions_rescaled = scaler.inverse_transform(
    final_predictions.values.reshape(-1, 1)
).flatten()

# Create future dates
future_dates = pd.date_range(
    start=data_daily.index[-1] + pd.Timedelta(days=1),
    periods=10,
    freq='D'
)

final_predictions_series = pd.Series(
    final_predictions_rescaled,
    index=future_dates
)

# Display predictions
print("\nFuture Quantity Predictions:")
print(final_predictions_series)

# 8. Final prediction graph
fig, ax = plt.subplots(figsize=(10, 5))

data_daily.plot(
    ax=ax,
    label='Historical Quantity'
)

final_predictions_series.plot(
    ax=ax,
    label='10-Day Forecast',
    marker='o'
)

ax.legend()
ax.set_xlabel('Date')
ax.set_ylabel('Quantity')
ax.set_title('Canteen Quantity Forecast - Next 10 Days')

plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

```
## OUTPUT

<img width="988" height="745" alt="image" src="https://github.com/user-attachments/assets/0ef74bd9-7f2a-4328-a41b-5c37f8413ae4" />

<img width="832" height="387" alt="image" src="https://github.com/user-attachments/assets/697724f5-1cce-4283-bfa3-891485eafb04" />

<img width="863" height="370" alt="image" src="https://github.com/user-attachments/assets/51eb1483-2606-4950-9f8f-2647894ac194" />

<img width="1110" height="787" alt="image" src="https://github.com/user-attachments/assets/02fdd39e-3a51-4cea-af42-73e1e96bfb99" />

## RESULT

Thus the program run successfully based on the Holt Winters Method model.

