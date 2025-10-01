import threading
import time
from datetime import datetime, timedelta
import os
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from stock_prediction_class import StockPrediction
from stock_prediction_numpy import StockData
from stock_prediction_lstm import LongShortTermMemory
from kafka_producer import send_prices
from config import TOPIC, KAFKA_BROKER

# ----------------------------
# CONFIG
# ----------------------------
STOCK_TICKER = 'RELIANCE.NS'
TIME_STEPS = 60
BATCH_SIZE = 16
EPOCHS = 1
PROJECT_FOLDER = './realtime_project'
TOKEN = 'realtime'
VALIDATION_DATE = pd.to_datetime('2021-01-01')
GITHUB_URL = ''

# ----------------------------
# SETUP STOCK OBJECT
# ----------------------------
stock_prediction = StockPrediction(
    ticker=STOCK_TICKER,
    start_date='2017-01-01',
    validation_date=VALIDATION_DATE,
    project_folder=PROJECT_FOLDER,
    github_url=GITHUB_URL,
    epochs=EPOCHS,
    time_steps=TIME_STEPS,
    token=TOKEN,
    batch_size=BATCH_SIZE
)

# ----------------------------
# START KAFKA PRODUCER THREAD
# ----------------------------
producer_thread = threading.Thread(target=send_prices, args=(stock_prediction,))
producer_thread.daemon = True
producer_thread.start()

print("Kafka producer started... sending real-time prices every minute.")

# ----------------------------
# LOAD MODEL
# ----------------------------
MODEL_PATH = os.path.join(PROJECT_FOLDER, 'model_weights.h5')
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Trained model not found at {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)
model.summary()

# ----------------------------
# REAL-TIME PREDICTION LOOP
# ----------------------------
data_handler = StockData(stock_prediction)
min_max = data_handler.get_min_max()

# Predict next 6 months (approx 180 days)
FUTURE_DAYS = 180

while True:
    try:
        # Fetch latest price
        df = data_handler.fetch_realtime_data()
        latest_price = df['Close'].iloc[-1]
        latest_date = pd.to_datetime(df.index[-1])
        print(f"Latest price: {latest_price} at {latest_date}")

        # Generate future dates & data
        start_future = latest_date + timedelta(days=1)
        end_future = latest_date + timedelta(days=FUTURE_DAYS)
        x_test, y_test, future_data = data_handler.generate_future_data(
            TIME_STEPS, min_max, start_future, end_future, latest_price
        )

        # Predict
        if x_test.shape[0] > 0:
            predictions = model.predict(x_test)
            predictions = min_max.inverse_transform(predictions)
            predictions_df = pd.DataFrame(predictions, columns=['Predicted_Price'])
            predictions_df['Date'] = future_data.index
            print(predictions_df.head())

            # Plot predictions
            plt.figure(figsize=(14, 5))
            plt.plot(future_data.index, future_data['Close'], color='green', label='Simulated Price')
            plt.plot(predictions_df['Date'], predictions_df['Predicted_Price'], color='red', label='Predicted Price')
            plt.xlabel('Date')
            plt.ylabel('Price [USD]')
            plt.legend()
            plt.title(f'{STOCK_TICKER} Future 6-Month Prediction')
            plt.show(block=False)
            plt.pause(0.1)
            plt.close()
        else:
            print("No future data to predict.")
        
        # Wait 1 minute before next iteration
        time.sleep(60)

    except Exception as e:
        print("Error in real-time prediction loop:", e)
        time.sleep(60)
