import streamlit as st
import speech_recognition as sr
from pyspark.sql import SparkSession
from pyspark.sql.functions import explode, split, col, lower, trim
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# Download VADER lexicon
nltk.download('vader_lexicon')

# Spark session
spark = SparkSession.builder.appName("SpeechWordCountWithSentiment").getOrCreate()

# Sentiment analyzer
sid = SentimentIntensityAnalyzer()

# --- Streamlit UI ---
st.title("🎤 Live Speech & Text Analysis")
st.markdown("You can either **speak** into the microphone or **type** text to analyze sentiment and word count.")

# Speech recognizer
r = sr.Recognizer()
r.pause_threshold = 0.8


def analyze_text(text):
    """Runs sentiment analysis and word count on given text."""
    # Sentiment analysis
    sentiment_scores = sid.polarity_scores(text)
    compound_score = sentiment_scores['compound']
    if compound_score >= 0.05:
        sentiment_label = "Positive"
    elif compound_score <= -0.05:
        sentiment_label = "Negative"
    else:
        sentiment_label = "Neutral"

    st.write(f"**Sentiment:** {sentiment_label} (score: {compound_score})")

    # Spark word count
    df = spark.createDataFrame([(text,)], ["text"])
    words_df = df.select(explode(split(lower(col("text")), "\\W+")).alias("word"))
    words_df = words_df.filter(trim(col("word")) != "")

    total_words = words_df.count()
    word_counts = words_df.groupBy("word").count().orderBy(col("count").desc())

    st.write(f"**Total words:** {total_words}")
    st.dataframe(word_counts.toPandas())


# --- 1. Microphone Capture ---
st.subheader("🎙 Speak into the microphone")
if st.button("Capture Speech"):
    with sr.Microphone() as source:
        st.info("Listening... Speak now.")
        r.adjust_for_ambient_noise(source)
        audio = r.listen(source, timeout=5, phrase_time_limit=10)

    try:
        text = r.recognize_google(audio)
        st.write(f"**You said:** {text}")
        analyze_text(text)
    except sr.UnknownValueError:
        st.error("❌ Could not understand audio")
    except sr.RequestError as e:
        st.error(f"⚠️ Speech recognition error: {e}")


# --- 2. Text Input ---
st.subheader("⌨️ Type your text")
user_input = st.text_area("Enter a sentence or paragraph:", "")
if st.button("Analyze Text"):
    if user_input.strip():
        analyze_text(user_input)
    else:
        st.warning("Please enter some text before analyzing.")
