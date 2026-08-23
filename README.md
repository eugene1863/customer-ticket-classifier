# Customer Ticket Classifier

A small REST API that classifies customer support tickets with a Multinomial Naive Bayes model.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app:app --reload
```

The API is available at `http://127.0.0.1:8000`. Interactive API documentation is at `/docs`.

## Endpoints

- `GET /health` reports service and training-data status.
- `GET /categories` lists the supported ticket categories.
- `POST /predict` classifies a ticket.

Example request:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://127.0.0.1:8000/predict `
  -ContentType 'application/json' `
  -Body '{"text":"I was charged twice for my order"}'
```

Example response:

```json
{"category":"billing","confidence":0.8381}
```

## Training data

Edit `data/tickets.csv` to add labeled examples. Restart the API to retrain the in-memory model. The CSV must contain `text` and `category` columns.

## Test

```powershell
python -m pytest
```
