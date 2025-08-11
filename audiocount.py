import speech_recognition as sr
from pyspark.sql import SparkSession
from pyspark.sql.functions import explode, split, col, lower, trim

# Setup Spark
spark = SparkSession.builder.appName("LiveSpeechWordCount").getOrCreate()

# Speech recognizer
r = sr.Recognizer()
r.pause_threshold = 0.8  # Silence before stopping recording

mic = sr.Microphone()

print("🎤 Speak something... (say 'exit' to quit)")

try:
    while True:
        with mic as source:
            r.adjust_for_ambient_noise(source)
            print("Listening...")
            # Wait max 5 sec for speech, record max 10 sec
            audio = r.listen(source, timeout=5, phrase_time_limit=10)

        try:
            # Recognize speech
            text = r.recognize_google(audio)
            print(f"You said: {text}")

            # Exit condition
            if "exit" in text.lower():
                print("👋 Exiting program.")
                break

            # Create DataFrame in Spark
            df = spark.createDataFrame([(text,)], ["text"])
            words_df = df.select(explode(split(lower(col("text")), "\\W+")).alias("word"))
            words_df = words_df.filter(trim(col("word")) != "")

            # Count total words
            total_words = words_df.count()

            # Count word frequency
            word_counts = words_df.groupBy("word").count().orderBy(col("count").desc())

            print(f"Total words: {total_words}")
            word_counts.show()

        except sr.UnknownValueError:
            print("❌ Could not understand audio")
        except sr.RequestError as e:
            print(f"⚠️ Speech recognition error: {e}")

except KeyboardInterrupt:
    print("\n🛑 Stopped listening.")
