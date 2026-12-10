"""The M1 tools wrapped as LangChain tools, which the agent's LLM can call.

How a wrapper works:
- The docstring and typed arguments become the tool's schema: that is all the LLM knows about the tool.
- `state` (InjectedState) and `tool_call_id` (InjectedToolCallId) are filled in by LangGraph's ToolNode. They are
  hidden from the LLM.
- The wrapper returns a LangGraph Command: the state update from the M1 tool, plus the ToolMessage the LLM reads
  next (the tool's compact content as JSON)."""
import json
from typing import Annotated, Literal
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from rag.agent.state import Requirement
from rag.agent.tools import SkillFinderTools, ToolResult

MAX_QUESTIONS_PER_ASK = 3
MAX_CLARIFICATION_ROUNDS = 2
ASK_CLARIFICATION = "ask_clarification"


def as_command(result: ToolResult, tool_call_id: str, name: str) -> Command:
    message = ToolMessage(json.dumps(result.content, default=str), tool_call_id=tool_call_id, name=name)
    return Command(update={**result.update, "messages": [message]})


def build_tools(skill_tools: SkillFinderTools) -> list:
    @tool
    def extract_criteria(text: str, state: Annotated[dict, InjectedState],
                         tool_call_id: Annotated[str, InjectedToolCallId], role: str | None = None):
        """Turn a job description or a free-text request into search criteria (skills, must-have or nice-to-have,
        years). Merges with the criteria already in this conversation: new information adds to or overrides them.
        Pass `role` when the user named one (e.g. "Backend developer"), else null.
        Returns the criteria and `missing_info`: what would materially improve the search."""
        return as_command(skill_tools.extract_criteria(state, text, role), tool_call_id, "extract_criteria")

    @tool
    def update_criteria(state: Annotated[dict, InjectedState], tool_call_id: Annotated[str, InjectedToolCallId],
                        add: list[Requirement] | None = None, remove: list[str] | None = None,
                        change_kind: dict[str, Literal["must", "nice"]] | None = None, role: str | None = None):
        """Edit the current criteria exactly: add requirements, remove requirements by name, change a requirement
        to "must" or "nice", or set the role. Use this when the user changes requirements after a search (e.g.
        "drop AWS", "make Docker a must-have"), then search and rank again."""
        additions = [requirement.model_dump() for requirement in add or []]
        return as_command(skill_tools.update_criteria(state, additions, remove, change_kind, role), tool_call_id, "update_criteria")

    @tool
    def count_matches(skills: list[str], state: Annotated[dict, InjectedState],
                      tool_call_id: Annotated[str, InjectedToolCallId]):
        """Count how many candidates in the pool show evidence of each skill. Use it when a must-have may be rare,
        to offer a broader alternative (e.g. "only 2 know Kafka; any message broker gives 14"), or to judge
        whether a vague request is searchable."""
        return as_command(skill_tools.count_matches(state, skills), tool_call_id, "count_matches")

    @tool
    def search_candidates(state: Annotated[dict, InjectedState], tool_call_id: Annotated[str, InjectedToolCallId],
                          limit: int = 30):
        """Find candidates for the current criteria (at most 30). Needs at least one must-have skill, or a role
        plus one skill; otherwise it returns an error naming what is missing. Returns how many were found and which
        requirements few candidates have. Call rank_candidates next to score them."""
        return as_command(skill_tools.search_candidates(state, limit), tool_call_id, "search_candidates")

    @tool
    def rank_candidates(state: Annotated[dict, InjectedState], tool_call_id: Annotated[str, InjectedToolCallId],
                        top_k: int = 10):
        """Score the found candidates against the criteria (reads each CV; slow). Returns up to `top_k` (max 10)
        candidates with a score out of 100, a verdict per requirement (met / partial / not_found) with a quote from
        the CV, strengths, gaps and missing must-haves. Use the user's number if they gave one."""
        return as_command(skill_tools.rank_candidates(state, top_k), tool_call_id, "rank_candidates")

    @tool
    def get_candidate_detail(candidate_id: int, state: Annotated[dict, InjectedState],
                             tool_call_id: Annotated[str, InjectedToolCallId], focus: str | None = None):
        """Read the full CV of a candidate in the current results, or the parts about `focus` (e.g. "team
        leadership"). Use it for follow-up questions about listed candidates ("why is 17 above 23?", "has 23 led a
        team?"). Do not search again for those."""
        return as_command(skill_tools.get_candidate_detail(state, candidate_id, focus), tool_call_id, "get_candidate_detail")

    @tool
    def search_cv_chunks(query: str, state: Annotated[dict, InjectedState],
                         tool_call_id: Annotated[str, InjectedToolCallId], candidate_ids: list[int] | None = None):
        """Search all CVs (or only `candidate_ids`) for passages about `query`. Use it for general questions that
        are not about finding the best candidates for a role, e.g. "who has worked with Spark?"."""
        return as_command(skill_tools.search_cv_chunks(state, query, candidate_ids), tool_call_id, "search_cv_chunks")

    @tool(ASK_CLARIFICATION)
    def ask_clarification(questions: list[str], assumptions_if_unanswered: list[str],
                          state: Annotated[dict, InjectedState], tool_call_id: Annotated[str, InjectedToolCallId]):
        """Ask the user up to 3 short questions, only about what would materially change the results. Also list the
        assumptions you would make if the user does not answer. Ends your turn: the questions go to the user.
        Limited to 2 rounds per search; after that this returns an error and you must search with your
        assumptions and state them."""
        rounds = state.get("clarification_rounds", 0)
        questions = [question.strip() for question in questions if question.strip()]
        problem = None
        if rounds >= MAX_CLARIFICATION_ROUNDS:
            problem = "Limit reached. Proceed with search using these assumptions, and state them."
        elif not questions or len(questions) > MAX_QUESTIONS_PER_ASK:
            problem = f"Ask between 1 and {MAX_QUESTIONS_PER_ASK} questions."
        if problem:
            return as_command(ToolResult({"error": problem}), tool_call_id, ASK_CLARIFICATION)
        reply = "\n".join(f"{n}. {q}" for n, q in enumerate(questions, start=1))
        if assumptions_if_unanswered:
            reply += "\n\nIf you'd rather not say, I'll assume: " + "; ".join(assumptions_if_unanswered) + "."
        return Command(update={
            "clarification_rounds": rounds + 1, "awaiting_answer": True,
            "messages": [ToolMessage(json.dumps({"asked": questions}), tool_call_id=tool_call_id, name=ASK_CLARIFICATION),
                         AIMessage(reply)],
        })

    return [extract_criteria, update_criteria, count_matches, search_candidates, rank_candidates,
            get_candidate_detail, search_cv_chunks, ask_clarification]
