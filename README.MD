# Dockerized ML API

A containerized Machine Learning API built with **FastAPI**, **Scikit-learn**, and **Docker**. The project trains a spam classification model, serves predictions through REST endpoints, and provides a reproducible deployment environment using Docker.

## Features

* Train a spam classification model
* Save and load trained models using Joblib
* Serve predictions through FastAPI
* Interactive API documentation with Swagger UI
* Containerized using Docker
* Easy deployment across different environments

## Tech Stack

* Python
* FastAPI
* Scikit-learn
* Pandas
* NumPy
* Joblib
* Docker

## Project Structure

```text
.
├── api/
│   ├── app.py
│   └── schemas.py
├── data/
├── model/
├── notebooks/
├── utils/
├── Dockerfile
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd dockerized-ml-api
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the API locally:

```bash
uvicorn api.app:app --reload
```

## Docker Usage

Build the Docker image:

```bash
docker build -t ml-api .
```

Run the container:

```bash
docker run -p 8000:8000 ml-api
```

## API Documentation

Once the application is running:

Swagger UI:

```text
http://localhost:8000/docs
```

ReDoc:

```text
http://localhost:8000/redoc
```

## Example Prediction Request

```http
POST /predict
```

Request body:

```json
{
  "text": "Congratulations! You have won a free prize."
}
```

Response:

```json
{
  "prediction": "spam"
}
```

## Learning Objectives

This project demonstrates:

* Building ML-powered APIs
* Serving models with FastAPI
* Dockerizing machine learning applications
* Creating reproducible deployment environments
* Preparing ML services for production deployment

## Future Improvements

* Model versioning
* Docker Compose integration
* CI/CD pipeline
* Cloud deployment (AWS)
* Monitoring and logging

## License

This project is intended for learning and educational purposes.
