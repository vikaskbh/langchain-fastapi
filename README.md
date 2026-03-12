# LangChain FastAPI App

Lightweight FastAPI app with LangChain and OpenAI. Query the model from the web UI or via POST `/search`.

## Run locally

```bash
cp .env.example .env   # edit .env and set OPENAI_API_KEY
pip install -r requirements.txt
uvicorn main:app --reload --port 8080
```

Open http://localhost:8080

## Run with Docker (hot reload)

```bash
docker compose up --build
```
