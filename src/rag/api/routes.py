import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from rag.agent.errors import CONFIGURATION, TIMEOUT, llm_error_kind
from rag.agent.graph import AgentReply, SkillFinderAgent
from rag.api.schemas import AgentChatResponse, ChatRequest, ChatResponse, MatchRequest, MatchResponse
from rag.constants import (
    INTERNAL_ERROR_DETAIL, LLM_TIMEOUT_DETAIL, LLM_UNAVAILABLE_DETAIL, MATCH_REQUEST_PREVIEW_CHARS,
    MATCH_TOP_N_DEFAULT, QUESTION_MAX_LENGTH, REQUIREMENT_EXTRACTION_FAILED_DETAIL,
)
from rag.matching.match_graph import MatchGraph
from rag.matching.requirements import RequirementExtractionError
from rag.memory.conversation_graph import ConversationGraph
from rag.repository.candidate_repository import CandidateRepository
from rag.service.candidate_names import candidate_ids_in, with_names

logger = logging.getLogger(__name__)
router = APIRouter()


def get_conversation_graph(request: Request) -> ConversationGraph:
    return request.app.state.conversation_graph  # created once at startup (see main.py lifespan)


def get_candidate_repository(request: Request) -> CandidateRepository:
    return request.app.state.candidate_repository


def get_match_graph(request: Request) -> MatchGraph:
    return request.app.state.match_graph


def get_agent(request: Request) -> SkillFinderAgent | None:
    """The Skill Finder agent, or None when AGENT_ENABLED=false (then the old graphs serve /chat and /match)."""
    return getattr(request.app.state, "agent", None)


@contextmanager
def llm_failures_as_http() -> Iterator[None]:
    """An LLM failure (from our LlmClient chain or the agent's models) becomes an HTTP status with a generic message;
    the details stay in the log. Timeout -> 504, unavailable -> 503, our own misconfiguration (bad key, bad request,
    unknown model) -> 500. Anything that is not an LLM failure passes through."""
    try:
        yield
    except Exception as error:
        kind = llm_error_kind(error)
        if kind is None:
            raise
        if kind == TIMEOUT:
            logger.warning("LLM timeout: %s", error)
            raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=LLM_TIMEOUT_DETAIL) from error
        if kind == CONFIGURATION:  # our fault, not the caller's
            logger.error("LLM misconfigured: %s", error)
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                                detail=INTERNAL_ERROR_DETAIL) from error
        logger.error("LLM unavailable: %s", error)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=LLM_UNAVAILABLE_DETAIL) from error


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# Plain def (not async): the RAG flow is blocking (embedding, psycopg, LLM call),
# so FastAPI runs it in a worker thread instead of freezing the event loop
@router.post("/chat", response_model=AgentChatResponse | ChatResponse)
def chat(chat_request: ChatRequest,
         agent: SkillFinderAgent | None = Depends(get_agent),
         conversation_graph: ConversationGraph = Depends(get_conversation_graph),
         candidate_repository: CandidateRepository = Depends(get_candidate_repository)):
    """The Skill Finder. A message can be a request for candidates ("best person for AWS deployments"), a pasted job
    description, an answer to the agent's questions, a change to the criteria, or a question about the candidates
    already listed. Send the returned conversation_id with the next message to continue."""
    if agent is not None:
        with llm_failures_as_http():
            reply = agent.ask(chat_request.question, chat_request.conversation_id)
        return agent_response(reply, candidate_repository)
    # AGENT_ENABLED=false: the old fixed-graph chat, with its original request limits and response
    if len(chat_request.question) > QUESTION_MAX_LENGTH:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=f"The question is longer than {QUESTION_MAX_LENGTH} characters.")
    with llm_failures_as_http():
        result = conversation_graph.ask(
            chat_request.question, chat_request.folder, chat_request.top_k, chat_request.conversation_id,
            chat_request.candidate_ids,
        )
    rag_answer = result.rag_answer  # refusal_reason is left out: not a ChatResponse field
    # The LLM only ever saw "candidate N": names are put back here, in the response, and nowhere else
    mentioned = candidate_ids_in(rag_answer.answer) + candidate_ids_in(result.standalone_question) + [
        source.candidate_id for source in rag_answer.sources if source.candidate_id is not None]
    names = candidate_repository.names_by_id(list(dict.fromkeys(mentioned))) if mentioned else {}
    sources = [asdict(source) | {"candidate_name": names.get(source.candidate_id)} for source in rag_answer.sources]
    return ChatResponse(answer=with_names(rag_answer.answer, names), sources=sources,
                        conversation_id=result.conversation_id,
                        standalone_question=with_names(result.standalone_question, names))


def agent_response(reply: AgentReply, candidate_repository: CandidateRepository) -> AgentChatResponse:
    """The agent and its tools only ever saw "candidate N". Names are put back here, in the response, and nowhere
    else: in the reply text and as candidate_name on each ranked candidate."""
    ranking = reply.ranking
    ranked_ids = [candidate["candidate_id"] for candidate in (ranking or {}).get("candidates", [])]
    mentioned = list(dict.fromkeys(candidate_ids_in(reply.reply) + ranked_ids))
    names = candidate_repository.names_by_id(mentioned) if mentioned else {}
    if ranking:
        ranking = {**ranking, "candidates": [candidate | {"candidate_name": names.get(candidate["candidate_id"])}
                                             for candidate in ranking["candidates"]]}
    return AgentChatResponse(reply=with_names(reply.reply, names), type=reply.type, criteria=reply.criteria,
                             ranking=ranking, conversation_id=reply.conversation_id)


@router.delete("/candidates/{candidate_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_candidate(candidate_id: int,
                     candidate_repository: CandidateRepository = Depends(get_candidate_repository)) -> None:
    """Removes a candidate with all its chunks and embeddings (ON DELETE CASCADE). Conversation checkpoints that
    mention the candidate keep only its id, never its CV text."""
    if not candidate_repository.delete(candidate_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No such candidate.")


@router.post("/match", response_model=AgentChatResponse | MatchResponse, deprecated=True)
def match(match_request: MatchRequest, response: Response,
          agent: SkillFinderAgent | None = Depends(get_agent),
          match_graph: MatchGraph = Depends(get_match_graph),
          conversation_graph: ConversationGraph = Depends(get_conversation_graph),
          candidate_repository: CandidateRepository = Depends(get_candidate_repository)):
    """Deprecated: use POST /chat. With the agent enabled, this sends the job description to the agent as the first
    message of a conversation and returns the same response as /chat (check `type`: the agent may ask a question
    first). With AGENT_ENABLED=false it is the original fixed ranking workflow."""
    if agent is not None:
        response.headers["Deprecation"] = "true"
        response.headers["Link"] = '</chat>; rel="successor-version"'
        message = match_request.jd_text
        if match_request.top_n != MATCH_TOP_N_DEFAULT:
            message += f"\n\n(Show the top {match_request.top_n} candidates.)"
        with llm_failures_as_http():
            reply = agent.ask(message, match_request.conversation_id)
        return agent_response(reply, candidate_repository)
    try:
        with llm_failures_as_http():
            result = match_graph.match(match_request.jd_text, match_request.top_n)
    except RequirementExtractionError as error:
        logger.warning("Requirement extraction failed: %s", error)
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            detail=REQUIREMENT_EXTRACTION_FAILED_DETAIL) from error
    conversation_id = match_request.conversation_id or str(uuid.uuid4())
    ranked = ", ".join(f"candidate {c['candidate_id']} ({c['score']:.2f})" for c in result["candidates"])
    conversation_graph.remember_match(
        conversation_id, "Match candidates to this job description: "
        + match_request.jd_text[:MATCH_REQUEST_PREVIEW_CHARS], result,
        f"Ranked {len(result['candidates'])} candidates: {ranked or 'none found'}.")
    names = candidate_repository.names_by_id([c["candidate_id"] for c in result["candidates"]])
    return MatchResponse(conversation_id=conversation_id, requirements=result["requirements"],
                         min_total_years=result["min_total_years"],
                         candidates=[c | {"candidate_name": names.get(c["candidate_id"])} for c in result["candidates"]])
