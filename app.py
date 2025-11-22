import os, time, threading, requests
from datetime import datetime
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from pyspark.sql import SparkSession
from pyspark.sql.functions import udf, col
from pyspark.sql.types import StringType

from dash import Dash, dcc, html, Input, Output
import dash_bootstrap_components as dbc
import plotly.express as px
from pyngrok import ngrok
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================
# 1. Configuration
# ============================================================
NEWS_API_KEY   = os.getenv("NEWS_API_KEY")
NGROK_AUTH     = os.getenv("NGROK_AUTH")
STREAM_DIR     = "/content/stream_input"
FETCH_INTERVAL = 180
MAX_FILES      = 500

os.makedirs(STREAM_DIR, exist_ok=True)

if NGROK_AUTH:
    ngrok.set_auth_token(NGROK_AUTH)

print("Configured. Streaming dir:", STREAM_DIR)

# ============================================================
# 2. News Fetcher (writes headlines as files for Spark)
# ============================================================
def safe_filename(prefix="news"):
    ts = int(time.time() * 1000)
    return f"{prefix}_{ts}.json"

def fetch_and_write():
    """Fetch latest headlines from NewsAPI and write to files."""
    url = f"https://newsapi.org/v2/top-headlines?language=en&pageSize=30&apiKey={NEWS_API_KEY}"
    try:
        resp = requests.get(url, timeout=15)
        resp.raise_for_status()
        articles = resp.json().get("articles", [])
    except Exception as e:
        print(f"[{datetime.now()}] Fetch error:", e)
        articles = []

    if not articles:
        articles = [{"title": f"Dummy headline {datetime.now()}",
                     "source": {"name": "Local"}}]

    written = 0
    for art in articles:
        title = art.get("title")
        if title:
            path = os.path.join(STREAM_DIR, safe_filename())
            with open(path, "w", encoding="utf-8") as f:
                f.write(title)
            written += 1

    # cleanup old files
    files = sorted(Path(STREAM_DIR).glob("news_*.json"), key=lambda p: p.stat().st_mtime)
    if len(files) > MAX_FILES:
        for p in files[:len(files)-MAX_FILES]:
            try: p.unlink()
            except: pass

    print(f"[{datetime.now()}] Wrote {written} headlines. Next fetch in {FETCH_INTERVAL}s")
    threading.Timer(FETCH_INTERVAL, fetch_and_write).start()

# ============================================================
# 3. Spark Session + Sentiment UDF
# ============================================================
spark = SparkSession.builder.appName("RealTimeNewsSentiment").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

analyzer = SentimentIntensityAnalyzer()

def classify_sentiment(text):
    """Map headline text to Positive / Negative / Neutral."""
    if not text or str(text).strip() == "":
        return "Neutral"
    score = analyzer.polarity_scores(str(text))["compound"]
    if score >= 0.05: return "Positive"
    elif score <= -0.05: return "Negative"
    return "Neutral"

sentiment_udf = udf(classify_sentiment, StringType())

# kill old queries if re-run
for q in spark.streams.active:
    q.stop()
    time.sleep(1)

# Streaming DataFrame
stream_df = spark.readStream.format("text").load(STREAM_DIR)
sentiment_df = stream_df.withColumn("sentiment", sentiment_udf(col("value")))

query = sentiment_df.writeStream.outputMode("append").format("memory").queryName("sentiment_results").start()
print("Spark streaming started...")

# start fetcher in background
fetch_and_write()

# ============================================================
# 4. Dash Dashboard
# ============================================================
app = Dash(__name__, external_stylesheets=[dbc.themes.CYBORG])
app.title = "News Sentiment Dashboard"

app.layout = dbc.Container([
    html.H2("📊 Real-Time News Sentiment Dashboard", className="text-center mt-3"),
    dcc.Interval(id="interval", interval=10000, n_intervals=0),  # refresh every 10s
    html.Hr(),
    dbc.Row([
        dbc.Col(dcc.Graph(id="pie-chart"), md=4),
        dbc.Col(dcc.Graph(id="bar-chart"), md=8),
    ]),
    html.Hr(),
    html.H4("📰 Latest Headlines"),
    html.Div(id="headline-list"),
], fluid=True)

def normalize_counts(df_pandas):
    df_pandas["sentiment"] = df_pandas["sentiment"].astype(str).str.title()
    order = ["Positive", "Neutral", "Negative"]
    counts = df_pandas["sentiment"].value_counts().reindex(order, fill_value=0).reset_index()
    counts.columns = ["sentiment", "count"]
    return df_pandas, counts

@app.callback(
    [Output("pie-chart", "figure"),
     Output("bar-chart", "figure"),
     Output("headline-list", "children")],
    [Input("interval", "n_intervals")]
)
def update_dashboard(n):
    try:
        sdf = spark.sql("SELECT value, sentiment FROM sentiment_results")
        df = sdf.toPandas() if sdf.count() > 0 else pd.DataFrame(columns=["value","sentiment"])
    except:
        return {}, {}, "Waiting for data..."

    if df.empty:
        return {}, {}, "No headlines yet..."

    df_norm, counts = normalize_counts(df)

    pie_fig = px.pie(counts, names="sentiment", values="count",
                     color="sentiment",
                     color_discrete_map={"Positive":"green","Neutral":"blue","Negative":"red"},
                     template="plotly_dark")
    bar_fig = px.bar(counts, x="sentiment", y="count", color="sentiment",
                     category_orders={"sentiment":["Positive","Neutral","Negative"]},
                     color_discrete_map={"Positive":"green","Neutral":"blue","Negative":"red"},
                     template="plotly_dark")

    latest = df_norm.tail(10).iloc[::-1]
    headlines = html.Ul([html.Li(f"{row['value']} ({row['sentiment']})") for _, row in latest.iterrows()])

    return pie_fig, bar_fig, headlines


if NGROK_AUTH:
    public_url = ngrok.connect(8050)
    print("Dashboard available at:", public_url)
else:
    print("Run locally at http://127.0.0.1:8050")

app.run(host="0.0.0.0", port=8050, debug=False)
