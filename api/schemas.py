from pydantic import BaseModel

class PredictionRequest(BaseModel):
    message: str 


class PredictionResponse(BaseModel):
    prediction: str
    spam_probability: float