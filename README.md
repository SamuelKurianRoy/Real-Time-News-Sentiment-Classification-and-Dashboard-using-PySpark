# News Sentiment Dashboard - Docker Setup

## Prerequisites
- Docker and Docker Compose installed
- API keys configured in `.env` file

## Quick Start

### Build and Run with Docker Compose
```bash
docker-compose up --build
```

The dashboard will be available at `http://localhost:8050`

### Build Docker Image Only
```bash
docker build -t news-sentiment-app .
```

### Run Docker Container
```bash
docker run -p 8050:8050 --env-file .env news-sentiment-app
```

## Environment Variables
Make sure your `.env` file contains:
```
NEWS_API_KEY=your_news_api_key
NGROK_AUTH=your_ngrok_auth_token
```

## Stop the Application
```bash
docker-compose down
```

## View Logs
```bash
docker-compose logs -f
```
