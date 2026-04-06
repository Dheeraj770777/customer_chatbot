HEAD
# customer_chatbot
the user can ask pertinent questions about the clients and fetch information.

# Customer Chatbot (FastAPI + Gradio + Google AI Studio)

This project creates an interactive customer support chatbot using your `data.txt` file as the knowledge base.

## Features

- FastAPI backend with modular architecture
- Retrieval-Augmented Generation (RAG) pipeline
- Google AI Studio generation via Gemini API
- Deterministic CSV analytics for totals/counts/highest/lowest style questions
- Gradio chat UI
- Reload endpoint to refresh data without restarting the app

## Analytics-Assistant-First Design

The assistant now follows an analytics-first execution order for better reliability:

1. Deterministic local analytics (Pandas) for calculations, grouping, ranking, cohorts, averages, and net spend.
2. Constrained SQL analytics path (DuckDB) for complex analytical prompts.
3. Structured deterministic rules for precise lookup-style prompts.
4. Gemini narrative fallback only when analytics paths do not apply.

This reduces hallucinations for business questions because numeric answers are computed from data, not generated.

## Project Structure

```
customer_chatbot/
├── app/
│   ├── api/routes/chat.py
│   ├── core/config.py
│   ├── models/schemas.py
│   ├── services/document_store.py
│   ├── services/rag_engine.py
│   ├── dependencies.py
│   └── main.py
├── ui/gradio_app.py
├── data.txt
├── requirements.txt
└── .env.example
```

## 1. Add Knowledge

Put your support knowledge into `data.txt`.

Example content:

```
Our return policy allows returns within 30 days with original invoice.
Refunds are processed in 5-7 business days.
For delivery issues, contact support@company.com.
```

## 2. Install Dependencies

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## 3. Configure Google AI Studio

Create `.env` from `.env.example` and set:

- `GOOGLE_API_KEY`
- `GOOGLE_MODEL` (default: `gemini-1.5-flash`)

## 4. Run FastAPI Backend

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs: http://127.0.0.1:8000/docs

## 5. Run Gradio UI

In a new terminal:

```bash
python ui/gradio_app.py
```

UI: http://127.0.0.1:7860

## 6. Reload Data After Editing data.txt

```bash
curl -X POST http://127.0.0.1:8000/api/reload
```

## API Endpoints

- `GET /` - service info
- `GET /api/health` - backend health and knowledge load status
- `POST /api/chat` - ask chatbot
- `POST /api/reload` - reload knowledge from `data.txt`

## Notes

- First run uses Google AI Studio API for generative responses.
- If `data.txt` is empty, the chatbot responds with guidance to populate it.
- You can switch models in `.env` or via environment variables.
>>>>>>> 749fee9 (Initial commit - customer chatbot project)
