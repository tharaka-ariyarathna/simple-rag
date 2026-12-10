from contextlib import asynccontextmanager
from fastapi import FastAPI
from rag.api.routes import router
from rag.bootstrap import build_rag_components


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: build long-lived objects once (DB pool, embedding model, LLM client); every request reuses them
    rag_components = build_rag_components()
    app.state.conversation_graph = rag_components.conversation_graph
    app.state.candidate_repository = rag_components.candidate_repository
    app.state.match_graph = rag_components.match_graph
    app.state.agent = rag_components.agent  # None when AGENT_ENABLED=false
    yield
    # Shutdown: release the HTTP clients and the DB pools
    rag_components.close()


app = FastAPI(title="Simple RAG", lifespan=lifespan)
app.include_router(router)
