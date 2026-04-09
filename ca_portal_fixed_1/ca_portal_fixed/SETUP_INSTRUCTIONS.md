# CA Portal — Setup Instructions

## 1. PostgreSQL Setup
Create the database before running the app:
```sql
CREATE DATABASE ca_portal;
```

Then set your credentials in `.env`:
```
DATABASE_URL=postgresql://postgres:yourpassword@localhost:5432/ca_portal
```

## 2. Install Dependencies
```bash
pip install -r requirements.txt
```

## 3. Train the Classifier (first time only)
Downloads `all-mpnet-base-v2` (~420 MB) and trains LogisticRegression on your dataset:
```bash
python scripts/train_model.py
```
Model saved to `models/ca_classifier_mpnet.pkl`.

## 4. Run the Server
```bash
python run.py                  # built-in HTTP server (no extra deps)
# OR
uvicorn backend.server:app --reload --port 8000   # FastAPI (requires uvicorn)
```
Opens at: http://localhost:8000

## 5. First Run — Demo Data
On first startup, if the DB is empty, demo articles are seeded automatically.
To re-seed manually:
```bash
python -c "from backend.pipeline import seed_demo_data; seed_demo_data()"
```

## Algorithm (as per project script)
| Component       | Tool                                      |
|-----------------|-------------------------------------------|
| Classification  | MPNet (all-mpnet-base-v2) + LogisticRegression |
| Deduplication   | Cosine similarity on MPNet embeddings (threshold 0.95) |
| Summarization   | BART-large-CNN (facebook/bart-large-cnn)  |
| Long articles   | LexRank (MPNet + networkx eigenvector centrality) |
| Database        | PostgreSQL (psycopg2)                     |
| API             | FastAPI / built-in HTTP server            |
| Scheduler       | APScheduler (every 30 min)                |

## Model Files
- `models/ca_classifier_mpnet.pkl` — trained LogisticRegression on MPNet embeddings
- BART and MPNet models are downloaded from HuggingFace automatically on first run
