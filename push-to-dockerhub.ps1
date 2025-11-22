# Docker Hub Push Script
# Replace 'yourusername' with your actual Docker Hub username

# Configuration
$DOCKER_USERNAME = "yourusername"
$IMAGE_NAME = "news-sentiment-dashboard"
$TAG = "latest"

# Build the image
Write-Host "Building Docker image..." -ForegroundColor Green
docker build -t ${IMAGE_NAME}:${TAG} .

# Tag the image for Docker Hub
Write-Host "Tagging image for Docker Hub..." -ForegroundColor Green
docker tag ${IMAGE_NAME}:${TAG} ${DOCKER_USERNAME}/${IMAGE_NAME}:${TAG}

# Login to Docker Hub (you'll be prompted for credentials)
Write-Host "Logging in to Docker Hub..." -ForegroundColor Green
docker login

# Push the image
Write-Host "Pushing image to Docker Hub..." -ForegroundColor Green
docker push ${DOCKER_USERNAME}/${IMAGE_NAME}:${TAG}

Write-Host "Done! Image available at: https://hub.docker.com/r/${DOCKER_USERNAME}/${IMAGE_NAME}" -ForegroundColor Green
