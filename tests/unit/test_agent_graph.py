"""The Skill Finder agent graph (M2), driven by a scripted chat model: each test lists the model's replies (tool
calls or text) and checks routing, state and the reply type. No real LLM, database or embeddings."""
from types import SimpleNamespace
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from rag.agent.graph import REPLY_ANSWER, REPLY_QUESTION, REPLY_RESULTS, SkillFinderAgent, earlier_turns
from rag.agent.langchain_tools import build_tools
from tests.unit.test_agent_tools import JD, tools as skill_tools

SYSTEM_PROMPT = "You are a test agent."


class ScriptedChatModel:
    """Returns the scripted AIMessages in order and records the messages it was given."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def invoke(self, messages, config=None, **kwargs):
        self.calls.append(messages)
        return self.replies.pop(0)


def call(name, call_id=None, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id or f"call_{name}"}])


def agent(*replies, answer_replies=(), resolver=None, max_tool_calls=12):
    found_tools, _, _ = skill_tools()
    model, answer_model = ScriptedChatModel(*replies), ScriptedChatModel(*answer_replies)
    graph = SkillFinderAgent(model, answer_model, build_tools(found_tools), InMemorySaver(), resolver=resolver,
                             system_prompt=SYSTEM_PROMPT, max_tool_calls=max_tool_calls)
    return graph, model, answer_model


def test_a_full_jd_runs_extract_search_rank_and_returns_results():
    graph, model, _ = agent(call("extract_criteria", text=JD), call("search_candidates"),
                            call("rank_candidates", top_k=2), AIMessage("Searched for: Python, Kubernetes ..."))

    reply = graph.ask(JD, "c1")

    assert reply.type == REPLY_RESULTS and reply.reply.startswith("Searched for")
    assert [c["candidate_id"] for c in reply.ranking["candidates"]] == [1, 2]
    assert [r["name"] for r in reply.criteria["requirements"]] == ["Python", "Kubernetes", "Terraform"]
    assert len(model.calls) == 4
    assert isinstance(model.calls[0][0], SystemMessage) and model.calls[0][0].content == SYSTEM_PROMPT


def test_ask_clarification_ends_the_turn_with_the_questions():
    graph, model, _ = agent(call("ask_clarification", questions=["Which cloud?", "How senior?"],
                                 assumptions_if_unanswered=["AWS"]))

    reply = graph.ask("I need a developer", "c2")

    assert reply.type == REPLY_QUESTION and "1. Which cloud?" in reply.reply and "AWS" in reply.reply
    assert len(model.calls) == 1  # no model call after the tool: the graph went to END
    assert graph.graph.get_state({"configurable": {"thread_id": "c2"}}).values["clarification_rounds"] == 1


def test_a_third_ask_is_refused_and_the_agent_continues():
    graph, model, _ = agent(
        call("ask_clarification", "a1", questions=["Q1?"], assumptions_if_unanswered=[]),
        call("ask_clarification", "a2", questions=["Q2?"], assumptions_if_unanswered=[]),
        call("ask_clarification", "a3", questions=["Q3?"], assumptions_if_unanswered=[]),
        AIMessage("Searching with my assumptions."))

    graph.ask("developer", "c3")
    graph.ask("any", "c3")
    reply = graph.ask("still vague", "c3")

    assert reply.type == REPLY_ANSWER
    refusal = [m for m in model.calls[-1] if isinstance(m, ToolMessage)][-1]
    assert "Limit reached" in refusal.content


def test_too_many_questions_are_refused():
    graph, _, _ = agent(call("ask_clarification", questions=["1?", "2?", "3?", "4?"], assumptions_if_unanswered=[]),
                        AIMessage("ok"))
    assert graph.ask("developer", "c4").type == REPLY_ANSWER


def test_tool_limit_switches_to_the_model_without_tools():
    graph, model, answer_model = agent(call("count_matches", "t1", skills=["Python"]),
                                       call("count_matches", "t2", skills=["Go"]),
                                       answer_replies=[AIMessage("Here is what I have.")], max_tool_calls=2)

    reply = graph.ask("count things", "c5")

    assert reply.reply == "Here is what I have." and len(model.calls) == 2 and len(answer_model.calls) == 1
    assert "maximum number of tool calls" in answer_model.calls[0][-1].content


def test_criteria_and_ranking_survive_to_the_next_turn_and_old_tool_messages_are_not_resent():
    graph, model, _ = agent(call("extract_criteria", text=JD), call("search_candidates"), call("rank_candidates"),
                            AIMessage("Ranked."), AIMessage("Candidate 1 is first because ..."))
    graph.ask(JD, "c6")

    reply = graph.ask("Why is candidate 1 first?", "c6")

    assert reply.type == REPLY_ANSWER and reply.ranking["candidates"][0]["candidate_id"] == 1
    last_call = model.calls[-1]
    assert not any(isinstance(m, ToolMessage) for m in last_call)  # earlier tool results come via the summary
    assert '"candidate_id": 1' in last_call[1].content  # the state summary
    assert [m.content for m in last_call if isinstance(m, HumanMessage)] == [JD, "Why is candidate 1 first?"]


def test_names_are_resolved_before_the_agent_and_ambiguous_names_skip_it():
    resolutions = {
        "Is Ines strong?": SimpleNamespace(question="Is candidate 1 strong?", clarification=None, candidate_ids=[1]),
        "And Sam?": SimpleNamespace(question="And Sam?", clarification="Which one do you mean?", candidate_ids=[]),
    }
    resolver = SimpleNamespace(resolve=lambda message, known: resolutions[message])
    graph, model, _ = agent(AIMessage("Yes."), resolver=resolver)

    graph.ask("Is Ines strong?", "c7")
    ambiguous = graph.ask("And Sam?", "c7")

    assert model.calls[0][-1].content == "Is candidate 1 strong?"  # the name never reached the model
    assert ambiguous.type == REPLY_QUESTION and len(model.calls) == 1
    assert graph.graph.get_state({"configurable": {"thread_id": "c7"}}).values["mentioned_candidates"] == [1]


def test_earlier_turns_keep_questions_and_final_replies_only():
    messages = [HumanMessage("q1"), call("count_matches", skills=["x"]),
                ToolMessage("{}", tool_call_id="call_count_matches"), AIMessage("a1"), HumanMessage("q2")]
    assert [m.content for m in earlier_turns(messages, 6)] == ["q1", "a1"]
