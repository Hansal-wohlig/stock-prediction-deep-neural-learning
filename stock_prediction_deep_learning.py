
import os
import secrets
import pandas as pd
import argparse
from datetime import datetime

from stock_prediction_class import StockPrediction
from stock_prediction_lstm import LongShortTermMemory
from stock_prediction_numpy import StockData
from stock_prediction_plotter import Plotter
from stock_prediction_readme_generator import ReadmeGenerator

os.environ["PATH"] += os.pathsep + 'C:/Program Files (x86)/Graphviz2.38/bin/'


def train_LSTM_network(stock):
    data = StockData(stock)
    plotter = Plotter(True, stock.get_project_folder(), data.get_stock_short_name(), data.get_stock_currency(), stock.get_ticker())
    (x_train, y_train), (x_test, y_test), (training_data, test_data) = data.download_transform_to_numpy(stock.get_time_steps(), stock.get_project_folder())
    plotter.plot_histogram_data_split(training_data, test_data, stock.get_validation_date())

    lstm = LongShortTermMemory(stock.get_project_folder())
    model = lstm.create_model(x_train)
    model.compile(optimizer='adam', loss='mean_squared_error', metrics=lstm.get_defined_metrics())
    history = model.fit(x_train, y_train, epochs=stock.get_epochs(), batch_size=stock.get_batch_size(), validation_data=(x_test, y_test),
                        callbacks=[lstm.get_callback()])
    print("saving weights")
    model.save(os.path.join(stock.get_project_folder(), 'model_weights.h5'))

    plotter.plot_loss(history)
    plotter.plot_mse(history)

    print("display the content of the model")
    baseline_results = model.evaluate(x_test, y_test, verbose=2)
    for name, value in zip(model.metrics_names, baseline_results):
        print(name, ': ', value)
    print()

    print("plotting prediction results")
    test_predictions_baseline = model.predict(x_test)
    test_predictions_baseline = data.get_min_max().inverse_transform(test_predictions_baseline)
    test_predictions_baseline = pd.DataFrame(test_predictions_baseline)
    test_predictions_baseline.to_csv(os.path.join(stock.get_project_folder(), 'predictions.csv'))

    test_predictions_baseline.rename(columns={0: stock.get_ticker() + '_predicted'}, inplace=True)
    test_predictions_baseline = test_predictions_baseline.round(decimals=0)
    test_predictions_baseline.index = test_data.index
    plotter.project_plot_predictions(test_predictions_baseline, test_data)

    generator = ReadmeGenerator(stock.get_github_url(), stock.get_token(), data.get_stock_short_name())
    generator.write()

    print("prediction is finished")


# The Main function requires 3 major variables
# 1) Ticker => defines the short code of a stock
# 2) Start date => Date when we want to start using the data for training, usually the first data point of the stock
# 3) Validation date => Date when we want to start partitioning our data from training to validation
if __name__ == '__main__':
    # Import tickers from the central config file
    from config import TICKERS

    # --- Training Configuration ---
    STOCK_START_DATE = pd.to_datetime("2017-01-01")
    STOCK_VALIDATION_DATE = pd.to_datetime("2022-01-01")
    EPOCHS = 50
    BATCH_SIZE = 32
    TIME_STEPS = 60
    GITHUB_URL = os.environ.get("GITHUB_URL_BASE", "")
    
    # Loop through each ticker and train a model
    for ticker in TICKERS:
        print(f"--- Starting Training for {ticker} ---")
        
        TODAY_RUN = datetime.today().strftime("%Y%m%d")
        TOKEN = ticker + '_' + TODAY_RUN + '_' + secrets.token_hex(16)
        
        print('Ticker: ' + ticker)
        print('Start Date: ' + STOCK_START_DATE.strftime("%Y-%m-%d"))
        print('Validation Date: ' + STOCK_VALIDATION_DATE.strftime("%Y-%m-%d"))
        print('Test Run Folder: ' + TOKEN)

        # Create a unique project run folder for each ticker
        PROJECT_FOLDER = os.path.join(os.getcwd(), TOKEN)
        if not os.path.exists(PROJECT_FOLDER):
            os.makedirs(PROJECT_FOLDER)

        stock_prediction = StockPrediction(
            ticker=ticker,
            start_date=STOCK_START_DATE,
            validation_date=STOCK_VALIDATION_DATE,
            project_folder=PROJECT_FOLDER,
            github_url=GITHUB_URL,
            epochs=EPOCHS,
            time_steps=TIME_STEPS,
            token=TOKEN,
            batch_size=BATCH_SIZE
        )
        
        # Execute Deep Learning model training
        try:
            train_LSTM_network(stock_prediction)
            print(f"--- Successfully Trained Model for {ticker} ---")
        except Exception as e:
            print(f"!!! Error training model for {ticker}: {e} !!!")
            # Optional: clean up failed directory
            # import shutil
            # shutil.rmtree(PROJECT_FOLDER)
        
    print("--- All Training Jobs Finished ---")