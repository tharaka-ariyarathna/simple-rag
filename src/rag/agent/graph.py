"""The Skill Finder agent: one model node and one tool node, in a loop.

    START -> agent --(tool calls)--> tools --> agent ...
             agent --(text reply)--> END
             tools --(ask_clarification succeeded)--> END

Hand-written instead of LangGraph's create_react_agent, because two things are custom: the ask_clarification -> END
edge, and the context the model sees (recent history + a summary of the state, not every old tool message).

The checkpointer saves AgentState per conversation_id (LangGraph's thread_id), so criteria and results survive
between turns. Names never enter the graph: NameResolver replaces them with "candidate N" before the agent runs."""
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from rag.agent.state import AgentState
from rag.constants import AGENT_HISTORY_MESSAGES, AGENT_MAX_TOOL_CALLS_PER_TURN
from rag.service.candidate_names import NameResolver, candidate_ids_in

SYSTEM_PROMPT_PATH = Path(__file__).resolve().parents[3] / "prompts" / "agent_system.md"
TOOL_LIMIT_NOTE = ("You have used the maximum number of tool calls for this turn. Do not call tools. Reply now with "
                   "what you have, and say what is still missing.")
REPLY_QUESTION, REPLY_RESULTS, REPLY_ANSWER = "question", "results", "answer"
# Agent conversations live in their own checkpoint namespace: conversations saved by the old ConversationGraph hold a
# different state shape (ChatState) and cannot be loaded into AgentState, so they stay with the old graph.
AGENT_THREAD_PREFIX = "agent:"


@dataclass
class AgentReply:
    conversation_id: str
    reply: str
    type: str  # question | results | answer
    criteria: dict | None
    ranking: dict | None
    candidates: list[dict] = field(default_factory=list)  # the last search's shortlist (the eval reads it)


def current_turn(messages: list[AnyMessage]) -> list[AnyMessage]:
    """The messages since the user's latest message, that message included."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index:]
    return messages


def earlier_turns(messages: list[AnyMessage], limit: int) -> list[AnyMessage]:
    """Earlier questions and final replies only. Old tool calls and tool results are left out: what they found is
    in the state summary, and an AI tool call without its ToolMessage would be rejected by the provider."""
    earlier = messages[:len(messages) - len(current_turn(messages))]
    texts = [m for m in earlier if isinstance(m, HumanMessage) or (isinstance(m, AIMessage) and not m.tool_calls)]
    return texts[-limit:] if limit else []


def state_summary(state: AgentState) -> str:
    """The working memory the model sees every call: criteria and results come from state, not from history."""
    ranking = state.get("ranking") or {}
    summary = {
        "criteria": state.get("criteria"),
        "a_full_jd_was_given": bool(state.get("jd_text")),
        "candidates_found": len(state.get("candidates") or []),
        "ranked": [{"candidate_id": c["candidate_id"], "score": c["score"]} for c in ranking.get("candidates", [])],
        "clarification_rounds_used": state.get("clarification_rounds", 0),
    }
    return "Current state of this conversation (JSON):\n" + json.dumps(summary, default=str)


class SkillFinderAgent:
    def __init__(self, model: Runnable, answer_model: Runnable, tools: list, checkpointer,
                 resolver: NameResolver | None = None, system_prompt: str | None = None,
                 max_tool_calls: int = AGENT_MAX_TOOL_CALLS_PER_TURN, history_messages: int = AGENT_HISTORY_MESSAGES):
        """model: the chat model with the tools bound. answer_model: the same without tools, used once the tool
        limit is reached so the model cannot call another tool."""
        self.model = model
        self.answer_model = answer_model
        self.resolver = resolver
        self.system_prompt = system_prompt or SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
        self.max_tool_calls = max_tool_calls
        self.history_messages = history_messages
        builder = StateGraph(AgentState)
        builder.add_node("agent", self.agent)
        builder.add_node("tools", ToolNode(tools))
        builder.add_edge(START, "agent")
        builder.add_conditional_edges("agent", self.route_after_agent, ["tools", END])
        builder.add_conditional_edges("tools", self.route_after_tools, ["agent", END])
        self.graph = builder.compile(checkpointer=checkpointer)

    # --- the turn -----------------------------------------------------------------------------------------------

    def ask(self, message: str, conversation_id: str | None = None) -> AgentReply:
        conversation_id = conversation_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": AGENT_THREAD_PREFIX + conversation_id},
                  # LangGraph's own step limit, a safety net above our tool-call limit (each tool round = 2 steps)
                  "recursion_limit": 2 * self.max_tool_calls + 10}
        before = self.graph.get_state(config).values
        message, clarification, resolved_ids = self.resolve_names(message, before)
        if clarification:  # a name fits several candidates: no LLM call, and the name is not stored
            return AgentReply(conversation_id, clarification, REPLY_QUESTION, before.get("criteria"),
                              before.get("ranking"), before.get("candidates", []))
        state = self.graph.invoke({"messages": [HumanMessage(message)], "awaiting_answer": False,
                                   "mentioned_candidates": list(dict.fromkeys(
                                       before.get("mentioned_candidates", []) + resolved_ids))},
                                  config, durability="exit")
        reply = state["messages"][-1]
        ranked_now = any(isinstance(m, ToolMessage) and m.name == "rank_candidates"
                         for m in current_turn(state["messages"]))
        kind = REPLY_QUESTION if state.get("awaiting_answer") else REPLY_RESULTS if ranked_now else REPLY_ANSWER
        return AgentReply(conversation_id, str(reply.content), kind, state.get("criteria"), state.get("ranking"),
                          state.get("candidates", []))

    def state_of(self, conversation_id: str) -> dict:
        """The saved state of a conversation (empty for an unknown one)."""
        return self.graph.get_state({"configurable": {"thread_id": AGENT_THREAD_PREFIX + conversation_id}}).values

    def resolve_names(self, message: str, state: dict) -> tuple[str, str | None, list[int]]:
        """Names become "candidate N" before anything else sees the message (the cloud LLM, the checkpoint)."""
        if self.resolver is None:
            return message, None, []
        known = list(state.get("mentioned_candidates", []))
        for candidate in (state.get("ranking") or {}).get("candidates", []):
            known.append(candidate["candidate_id"])
        resolution = self.resolver.resolve(message, known)
        return resolution.question, resolution.clarification, resolution.candidate_ids

    # --- nodes and routing --------------------------------------------------------------------------------------

    def tool_calls_this_turn(self, state: AgentState) -> int:
        return sum(isinstance(m, ToolMessage) for m in current_turn(state["messages"]))

    def agent(self, state: AgentState) -> dict:
        at_limit = self.tool_calls_this_turn(state) >= self.max_tool_calls
        messages = [SystemMessage(self.system_prompt), SystemMessage(state_summary(state)),
                    *earlier_turns(state["messages"], self.history_messages), *current_turn(state["messages"])]
        if at_limit:
            messages.append(SystemMessage(TOOL_LIMIT_NOTE))
        response = (self.answer_model if at_limit else self.model).invoke(messages)
        update = {"messages": [response]}
        if not response.tool_calls:  # the final reply: remember who it mentions, for name resolution next turn
            mentioned = candidate_ids_in(str(response.content))
            update["mentioned_candidates"] = list(dict.fromkeys(state.get("mentioned_candidates", []) + mentioned))
        return update

    @staticmethod
    def route_after_agent(state: AgentState) -> str:
        return "tools" if state["messages"][-1].tool_calls else END

    @staticmethod
    def route_after_tools(state: AgentState) -> str:
        """ask_clarification ends the turn: its questions are the reply. Any other tool goes back to the model."""
        return END if state.get("awaiting_answer") else "agent"

