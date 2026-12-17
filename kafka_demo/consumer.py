"""Read the messages from the Kafka topic "hello" and print them.

Run:  python kafka_demo/consumer.py   (stop it with Ctrl+C)
"""

from confluent_kafka import Consumer

consumer = Consumer (
    {
        "bootstrap.servers":"localhost:9092",
        "group.id" : "hello-readers",       # This consumer's group: Kafka remembers where the group stopped reading
        "auto.offset.reset" : "earliest",   # A brand-new group starts from the first message (offset 0)
    }
)

consumer.subscribe (["hello"])  # Which topics to read.

print ("Waiting for messages.... (Ctrl + C to Stop)")
try:
    while True:
        message = consumer.poll(1.0)  # Wait upto 1 sec for the next message
        if message is None:
            continue  # Nothing new yet: Keep waiting 
        if message.error():
            print (f"Error:{message.error()}")
            continue 
        text = message.value().decode ("utf-8") #Bytes back to text
        print (f"Reveived (offset {message.offset()}): {text}")

except KeyboardInterrupt:
    pass  #Ctrl + C: Leave the loop quietly 
finally:
    consumer.close()  #Tell Kafka we're leaving, and save our place