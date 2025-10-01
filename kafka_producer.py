import json
import time
import yfinance as yf
from kafka import KafkaProducer
from config import KAFKA_BROKER, TOPIC, TICKERS, FETCH_INTERVAL_SECONDS

def create_producer():
    """Creates a Kafka producer."""
    try:
        producer = KafkaProducer(
            bootstrap_servers=KAFKA_BROKER,
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            retries=5,  # Retry on failure
            request_timeout_ms=30000
        )
        print("Kafka producer created successfully.")
        return producer
    except Exception as e:
        print(f"Error creating Kafka producer: {e}")
        return None

def fetch_and_send_data(producer):
    """Fetches latest stock data using yfinance and sends it to Kafka."""
    print(f"Fetching data for tickers: {TICKERS}")
    for ticker in TICKERS:
        try:
            stock = yf.Ticker(ticker)
            # Get the most recent intra-day data
            data = stock.history(period='1d', interval='1m')
            if not data.empty:
                latest = data.iloc[-1]
                message = {
                    'ticker': ticker,
                    'price': latest['Close'],
                    'timestamp': latest.name.isoformat() # Use ISO format for timestamps
                }
                producer.send(TOPIC, value=message)
                print(f"Sent: {message}")
            else:
                print(f"No data found for {ticker} at this time.")
        except Exception as e:
            print(f"Error fetching or sending data for {ticker}: {e}")

def main():
    """Main function to run the producer."""
    producer = create_producer()
    if not producer:
        return

    while True:
        fetch_and_send_data(producer)
        print(f"Waiting for {FETCH_INTERVAL_SECONDS} seconds before next fetch...")
        time.sleep(FETCH_INTERVAL_SECONDS)

if __name__ == "__main__":
    main()