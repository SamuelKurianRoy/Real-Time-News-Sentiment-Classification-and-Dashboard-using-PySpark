# Use Python 3.11 slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies for PySpark and Java
RUN apt-get update && apt-get install -y \
    default-jdk-headless \
    procps \
    && rm -rf /var/lib/apt/lists/*

# Set Java home environment variable
ENV JAVA_HOME=/usr/lib/jvm/default-java
ENV PATH="${JAVA_HOME}/bin:${PATH}"

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Create stream directory
RUN mkdir -p /content/stream_input

# Expose port for Dash app
EXPOSE 8050

# Run the application
CMD ["python", "app.py"]
