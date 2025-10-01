import json
import os
import numpy as np
import pandas as pd
from kafka import KafkaConsumer
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

from config import KAFKA_BROKER, TOPIC

# --- Configuration ---
TIME_STEPS = 60
MODEL_PATH_TEMPLATE = '{ticker}_{date}_*/*.h5' # Assumes model is in a dated subfolder

# --- In-memory data stores ---
price_history = {} # Dictionary to hold recent prices for each ticker
scalers = {} # Dictionary to hold scalers for each ticker
models = {} # Dictionary to hold loaded models for each ticker

def create_consumer():
    """Creates and returns a Kafka consumer."""
    try:
        consumer = KafkaConsumer(
            TOPIC,
            bootstrap_servers=KAFKA_BROKER,
            value_deserializer=lambda m: json.loads(m.decode('utf-8')),
            auto_offset_reset='latest' # Start from the latest message
        )
        print("Kafka consumer created successfully.")
        return consumer
    except Exception as e:
        print(f"Error creating Kafka consumer: {e}")
        return None

def find_model_path(ticker):
    """Finds the path to the latest model file for a given ticker."""
    # This is a placeholder. In a real system, you'd have a more robust way
    # to locate the correct model, perhaps from a config file or a model registry.
    # For now, we'll search for a folder starting with the ticker name.
    for dir_name in os.listdir('.'):
        if dir_name.startswith(ticker):
            model_dir = dir_name
            model_files = [f for f in os.listdir(model_dir) if f.endswith('model_weights.h5')]
            if model_files:
                return os.path.join(model_dir, model_files[0])
    return None

def load_model_and_scaler(ticker):
    """Loads the model and creates a scaler for a given ticker."""
    if ticker not in models:
        model_path = find_model_path(ticker)
        if model_path and os.path.exists(model_path):
            print(f"Loading model for {ticker} from {model_path}...")
            models[ticker] = load_model(model_path)
            scalers[ticker] = MinMaxScaler(feature_range=(0, 1))
            # We need to fit the scaler on the same data used for training.
            # We'll load the historical data for that.
            history_data_path = os.path.join(os.path.dirname(model_path), f'downloaded_data_{ticker}.csv')
            if os.path.exists(history_data_path):
                history_df = pd.read_csv(history_data_path)
                # --- Data Cleaning Step ---
                # Force column to numeric, coercing errors to NaN, then drop them.
                history_df['Close'] = pd.to_numeric(history_df['Close'], errors='coerce')
                history_df.dropna(subset=['Close'], inplace=True)
                # --- End Data Cleaning ---
                training_data = history_df['Close'].values.reshape(-1, 1)
                scalers[ticker].fit(training_data)
                print(f"Scaler for {ticker} fitted on historical data.")
            else:
                print(f"Warning: Could not find historical data to fit scaler for {ticker}. Predictions may be inaccurate.")
        else:
            print(f"Model for {ticker} not found. Cannot make predictions.")
            return False
    return True

def predict(ticker, data):
    """Generates a prediction for a given ticker and data."""
    if not load_model_and_scaler(ticker):
        return

    if ticker not in price_history:
        price_history[ticker] = []

    price_history[ticker].append(data['price'])

    # Maintain the sliding window of size TIME_STEPS
    if len(price_history[ticker]) > TIME_STEPS:
        price_history[ticker].pop(0)

    # We can only predict if we have enough data
    if len(price_history[ticker]) == TIME_STEPS:
        # Reshape and scale the input
        input_data = np.array(price_history[ticker]).reshape(-1, 1)
        scaled_input = scalers[ticker].transform(input_data)
        X_test = np.reshape(scaled_input, (1, TIME_STEPS, 1))

        # Make a prediction
        predicted_price_scaled = models[ticker].predict(X_test)
        predicted_price = scalers[ticker].inverse_transform(predicted_price_scaled)

        print(f"--- Prediction for {ticker} ---")
        print(f"Input data window (last 5 prices): {price_history[ticker][-5:]}")
        print(f"Predicted next price: {predicted_price[0][0]:.2f}")
        print("---------------------------")

def main():
    """Main function to run the consumer and make predictions."""
    consumer = create_consumer()
    if not consumer:
        return

    print("Waiting for messages from Kafka...")
    for message in consumer:
        data = message.value
        ticker = data.get('ticker')
        if ticker:
            predict(ticker, data)

if __name__ == "__main__":
    main()