import threading
import time
import subprocess

def run_producer():
    """Runs the Kafka producer in a separate process."""
    print("Starting Kafka producer...")
    # We use subprocess to ensure it runs in a completely separate process,
    # avoiding potential GIL issues with CPU-bound tasks in threads.
    producer_process = subprocess.Popen(['python', 'kafka_producer.py'])
    return producer_process

def run_consumer():
    """Runs the Kafka consumer in the main thread."""
    print("Starting Kafka consumer...")
    # Using subprocess here as well for consistency and process separation.
    consumer_process = subprocess.Popen(['python', 'kafka_consumer.py'])
    return consumer_process

def main():
    """Starts and manages the producer and consumer."""
    producer = run_producer()
    # Give the producer a moment to start up and potentially send the first message
    time.sleep(5)
    consumer = run_consumer()

    try:
        # Wait for the processes to complete. They are in infinite loops,
        # so this will effectively run until manually stopped (e.g., with Ctrl+C).
        producer.wait()
        consumer.wait()
    except KeyboardInterrupt:
        print("\nShutting down...")
        producer.terminate() # Send SIGTERM to the producer
        consumer.terminate() # Send SIGTERM to the consumer
        producer.wait()
        consumer.wait()
        print("Producer and consumer shut down gracefully.")

if __name__ == "__main__":
    main()