from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from classifier import TicketClassifier


app = FastAPI(
    title="Customer Ticket Classifier",
    description="Classify support tickets with a Multinomial Naive Bayes model.",
    version="1.0.0",
)
classifier = TicketClassifier()


class TicketRequest(BaseModel):
    text: str = Field(min_length=3, max_length=2000, description="Customer ticket text")


class PredictionResponse(BaseModel):
    category: str
    confidence: float = Field(ge=0, le=1)


@app.get("/health")
def health() -> dict[str, str | int]:
    return {"status": "ok", "categories": len(classifier.categories), "training_samples": classifier.sample_count}


@app.get("/categories")
def categories() -> dict[str, list[str]]:
    return {"categories": classifier.categories}


@app.post("/predict", response_model=PredictionResponse)
def predict_ticket(ticket: TicketRequest) -> PredictionResponse:
    text = ticket.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Ticket text cannot be blank")

    category, confidence = classifier.predict(text)
    return PredictionResponse(category=category, confidence=round(confidence, 4))
