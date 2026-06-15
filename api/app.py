from fastapi import FastAPI, HTTPException

from api.schemas import PredictionRequest, PredictionResponse
from utils.logger import logger
from model.inference import predict_message

logger.info(msg = "Spam classifier API started")

app = FastAPI(
    title = "Spam Classifier API",
    description="API for detecting spam messages using NLP and Logistic Regression",
    version="1.0.0"
)

@app.get(
        '/health',
        summary="Health Check",
        description="Check whether the API is running."
)


def health():

    logger.info(msg = "Health check endpoint called")
    return {
        "status": "running" 
    }

@app.post(
        '/predict',
        summary="Predict Spam",
        response_model=PredictionResponse,
        description="Classify a message as spam or ham"
)
def predict_route(request: PredictionRequest):

    try : 

        logger.info(msg = "Prediction request recieved")

        message = request.message

        result = predict_message(message)

        logger.info(f"Prediction result: {result}")

        return result
    
    except Exception as e:
        logger.error(msg = f"Prediction failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

if __name__ == "__main__":
    app.run(debug=True)


""" 
Run this in powershell - 
Invoke-RestMethod `
  -Uri "http://127.0.0.1:5000/predict" `
  -Method POST `
  -ContentType "application/json" `
  -Body '{"message":"Claim your free reward now"}'
"""