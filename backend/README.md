# Backend (FastAPI + PostgreSQL)

## Setup (backend folder ke andar)
1. `python -m venv venv`
2. Activate: Windows `venv\Scripts\activate`, Mac/Linux `source venv/bin/activate`
3. `pip install -r requirements.txt`
4. `.env.example` ko copy karke `.env` banayein.
5. PostgreSQL chalayein: `docker compose up -d`
   (Docker ke baghair: PostgreSQL install karein, user/database banayein aur `DATABASE_URL` set karein.)
6. Trained model `ai/models/best_model.keras` par rakhein.
7. `uvicorn app.main:app --reload`

API docs: http://localhost:8000/docs
Tests: `python -m pytest`

TensorFlow version wahi rakhein jis se model train hua tha, warna model load hone mein masla aa sakta hai.

## API contract (frontend ke liye)
| Method | URL | Kaam |
|---|---|---|
| GET | `/api/v1/health` | model aur database ka status |
| POST | `/api/v1/predictions` | multipart field `file` (JPEG/PNG, max 10 MB) |
| GET | `/api/v1/predictions?limit=20&offset=0` | history |
| GET | `/api/v1/predictions/{id}` | aik record |

Response:
```json
{"id": "...", "created_at": "...", "filename": "scan.jpg",
 "predicted_class": "glioma", "confidence": 0.97,
 "scores": {"glioma": 0.97, "meningioma": 0.02, "no_tumor": 0.0, "pituitary": 0.01},
 "model_name": "Custom CNN", "model_version": "1.0",
 "saved": true, "disclaimer": "..."}
```
Scores 0 se 1 tak hain. Error format: `{"detail": "..."}` (422 mein `detail` list hoti hai).

```js
const form = new FormData();
form.append("file", file);
const res = await fetch("http://localhost:8000/api/v1/predictions", { method: "POST", body: form });
const data = await res.json();
```

## Abhi shamil nahi
Login/authentication nahi hai, is liye ise public internet par deploy na karein: history har koi dekh sakta hai.
Filename save hota hai, is liye filenames mein patient ka naam na rakhein. Images save nahi hotin.
