# research-engine

Medical research engine with a Python backend and React frontend.

## Structure

- `bachend/` - backend services, agents, skills, data connectors, API, tests
- `frontend/` - Vite + React dashboard running on port 3000

## Local Run

### Backend

```powershell
cd bachend
.\venv2\Scripts\python.exe -m uvicorn bachend.src.api.main:app --host 0.0.0.0 --port 8000
```

### Frontend

```powershell
cd frontend
npm install
npm run dev
```

## URLs

- Frontend: `http://localhost:3000`
- Backend API: `http://localhost:8000`
- Health: `http://localhost:8000/health`
- Reports index: `http://localhost:8000/reports-index`