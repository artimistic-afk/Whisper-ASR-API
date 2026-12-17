"""Send 3 test messages to the Kafka topic "hello".

Run:  python kafka_demo/producer.py   (Kafka must be running: docker compose up -d)
"""

from confluent_kafka import Producer 

# Where kafka is: The port we opened in docker-compose.yml
producer = Producer ({"bootstrap.servers":"localhost:9092"})

def delivered (error, message):
    """Kafka calls this once for every message, to say whether it arrived."""
    if error:
        print (f"Failed: {error}")
    else:
        print (
            f"Delivered to topic '{message.topic()}',"
            f"partition {message.partition()}, offset {message.offset()}"
        )

for number in range (1 , 4):
    text = f"Hello from the producer, message {number}"
    # Kafka stores bytes, so the text is encoded to bytes first
    producer.produce ("hello", value = text.encode("utf-8"),callback = delivered)

producer.flush() # Wait until every message has really been sent
    