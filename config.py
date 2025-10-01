# Kafka and yfinance configuration

KAFKA_BROKER = 'localhost:9092'
TOPIC = 'stock_prices'
# Use a major index or a list of active stocks for the producer
TICKERS = ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS']
# Fetch data every 1 minute. Note: yfinance has limitations on frequency.
FETCH_INTERVAL_SECONDS = 60