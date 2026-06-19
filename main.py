from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import uvicorn
from routes.analysis_route import router as analysis_route

app = FastAPI(title="API HOG-Dog")

# Inclui as rotas separadas
app.include_router(analysis_route)

# Monta a pasta 'static' para servir o HTML
app.mount("/", StaticFiles(directory="static", html=True), name="static")
