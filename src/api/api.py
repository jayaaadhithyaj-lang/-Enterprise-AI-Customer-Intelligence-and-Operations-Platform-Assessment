from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.routes import router
from src.common.database import create_tables, close_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    create_tables()
    yield
    close_database()


app = FastAPI(
    title="Enterprise AI Customer Intelligence API",
    description="Enterprise AI RAG and customer intelligence platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
