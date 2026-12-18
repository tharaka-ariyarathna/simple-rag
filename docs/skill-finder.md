# Skill Finder: full implementation and evaluation record

Single source of truth for the Skill Finder (agentic candidate search). It covers the plan, what was actually built,
what was planned but skipped, every evaluation run and its result, and what is left. Written so a new chat can pick
up the work from this file alone. Companion docs: `PROJECT_CONTEXT.md` (whole project, section 16 is a summary of
this file), `docs/agentic-migration-map.md` (old code → tool mapping, written before the build), `prompts/agent_system.md`
(the agent's system prompt), and the decision log doc (https://claude.ai/artifact/EBCgHuBKsA4SXvfevnKeYm).

Last updated: 2026-12-10. Repository state: `main` at `87b0074` (PR #8 merged, feature branch
`feature/agentic-skill-finder`).

---

## 1. What the Skill Finder is

A conversational agent for recruiters. The user writes a request ("best person for AWS deployments", or pastes a
job description) and the agent:
1. turns it into search criteria (must-have and nice-to-have skills, years, role),
2. searches the anonymised CV pool,
3. ranks the candidates with a score out of 100, a verdict per requirement with a quote from the CV, strengths and gaps,
4. answers follow-ups about the listed candidates, edits the criteria, or asks clarifying questions.

It replaces the fixed workflows `MatchGraph` (`/match`) and `ConversationGraph` (`/chat`), but the old graphs stay in
the code until the user approves deleting them. The agent reuses their scoring code, so the ranking logic is unchanged.

---

## 2. The plan (as written before building, `docs/agentic-migration-map.md`)

Milestones:
- **M0** migration map: map every piece of existing code to a tool or to "stays outside the agent". Done (`4c391c5`).
- **M1** agent state and tools as plain functions, with no LLM. Done (`fecd696`).
- **M2** agent graph, LangChain tool wrappers, system prompt, tool-calling model chain, unit tests. Done (`79a44cc`).
- **M3** wire the agent into `/chat` and `/match`, new response shape, evals of the agent. Done in code (`b8bda20`).
  The agent eval was **not run** (see section 6).
- **M4** delete the old graphs and their tests, once approved. **Not started.**

Design rules from the plan:
- One agent node (tool-calling LLM) plus one tool node, in a loop, with the same Postgres checkpointer.
- **Names never enter the agent.** `NameResolver` replaces names with "candidate N" before the agent sees a message.
- Every loop is capped: 12 tool calls per turn, 2 clarification rounds per search, 3 questions per clarification.
- The agent keeps the fixed-workflow ranking code. It does not rewrite the judge or the score.
- Keep the agent only if it beats the fixed graphs on the same evals.

---

## 3. What was actually built

### 3.1 Agent core (`src/rag/agent/`)
| File | What it does |
|---|---|
| `state.py` | `AgentState` (TypedDict): `messages` (reducer `add_messages`), `criteria`, `jd_text`, `candidates`, `ranking`, `clarification_rounds`, `awaiting_answer`, `mentioned_candidates`. `Requirement` (name, synonyms, kind must/nice, min_years) and `SearchCriteria` (role, requirements, min_total_years, other_constraints, assumptions, source) as pydantic models; stored as dicts in the state. |
| `criteria.py` | Pure rules: convert the existing extraction output, `merge` (same name replaces, others kept), `edit` (add, remove, change kind; unknown names reported), `floor_problem` (D1: at least one must-have skill, or a role plus one skill), `missing_info`, `query_text` (search text when there is no JD). |
| `tools.py` | Eight tools as plain functions returning `ToolResult(content, update)`. Errors are returned as text, never raised. |
| `langchain_tools.py` | The same tools as LangChain tools for the LLM. `InjectedState` and `InjectedToolCallId` are hidden from the model. Returns LangGraph `Command` updates. |
| `graph.py` | `SkillFinderAgent`: `START → agent ⇄ tools`; `ask_clarification` ends the turn. Hand-written instead of `create_react_agent` because of that edge and because the model sees a summary of the state, not every old tool message. |
| `model.py` | Tool-calling chat-model chain: `ChatOpenAI` for Groq, OpenRouter and Ollama (`/v1`), with `.with_fallbacks`. The model without tools is used once the per-turn limit is reached. |
| `errors.py` | One mapping of LLM errors to `timeout / unavailable / configuration`, for both the LangChain models (openai exceptions) and our `LlmClient` chain. |
| `ledger_callback.py` | LangChain callback that writes each model call (including each fallback attempt) to `llm_calls` with purpose `agent`. |

### 3.2 The eight tools
| Tool | What it does | Calls underneath |
|---|---|---|
| `extract_criteria(text, role?)` | Turns a request or JD into criteria; merges with current criteria; returns `missing_info`. Text ≥ 300 chars is treated as a JD and kept as `jd_text`. | `RequirementExtractor` + `parse_requirements` with one repair attempt |
| `update_criteria(add?, remove?, change_kind?, role?)` | Exact edits without an LLM. Clears `jd_text` (the criteria no longer match the JD). | `criteria.edit` |
| `count_matches(skills)` | How many candidates show evidence of each skill, to offer a broader alternative. | `rag_service.search_chunks` per skill, deduplicated by candidate |
| `search_candidates(limit ≤ 30)` | Shortlist for the current criteria; reports which requirements are weak (fewer than 3 candidates). | `MatchGraph.prefilter`, `search`, `shortlist` (unchanged) |
| `rank_candidates(top_k ≤ 10)` | Judges and ranks the first 10 of the shortlist, one at a time. Score shown ×100. | `MatchGraph.judge`, `MatchGraph.rank` (unchanged) |
| `get_candidate_detail(candidate_id, focus?)` | Full redacted CV, or the paragraphs about `focus` for long CVs. Only for candidates in the current results. | `CandidateRepository.cv_text` |
| `search_cv_chunks(query, candidate_ids?)` | General questions about the CVs that are not a ranking request ("who has used Spark?"). | `rag_service.search_chunks` |
| `ask_clarification(questions, assumptions_if_unanswered)` | Up to 3 questions, max 2 rounds per search. Ends the turn. | none |

### 3.3 API (`src/rag/api/`)
- **`POST /chat`** → `AgentChatResponse`: `reply`, `type` (`question` | `results` | `answer`), `criteria`,
  `ranking` (candidates with `candidate_name`, `score` 0–100, `verdicts`, `strengths`, `gaps`,
  `missing_must_haves`), `conversation_id`. `question` accepts up to 20,000 characters so a pasted JD works.
  The old limit of 1,000 characters is kept only when `AGENT_ENABLED=false`.
- **`POST /match`**: deprecated. With the agent on it forwards `jd_text` (plus "Show the top N candidates." when
  `top_n` differs from the default) to the agent and returns the `/chat` shape, with `Deprecation: true` and a
  `Link: </chat>; rel="successor-version"` header. With the agent off it runs the old `MatchGraph`.
- **`DELETE /candidates/{id}`**: unchanged.
- LLM failures: timeout → 504, unavailable → 503, configuration → 500 with a generic message
  (`llm_failures_as_http` in `routes.py`).
- Names: `agent_response()` puts names back only in the response (`with_names` in the reply text and
  `candidate_name` on each ranked candidate).

### 3.4 Configuration
| Variable | Default | Meaning |
|---|---|---|
| `AGENT_ENABLED` | `true` | `false` keeps the old `/chat` and `/match` working |
| `AGENT_LLM_CHAIN` | `groq,openrouter,ollama` | tool-capable providers only; gemini is rejected |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model with tool calling (checked) |
| `OPENROUTER_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b:free` | the 3-super free model was withdrawn (404); ultra checked with a real tool call |
| `OLLAMA_MODEL` | `qwen2.5:7b` | supports tool calling; `llama3.2:3b` does not |

Constants (`constants.py`): `AGENT_MAX_TOOL_CALLS_PER_TURN = 12`, `AGENT_HISTORY_MESSAGES = 6`,
`AGENT_LLM_MAX_RETRIES = 6` (a rate-limited cloud call waits and retries before the next model is tried).

### 3.5 Bootstrap (`bootstrap.py`)
`build_agent()` builds the tools from `SkillFinderTools` (using the existing `RagService`, `MatchGraph`,
`CandidateRepository`, and `RequirementExtractor` on the answer chain), then `build_agent_models` and `SkillFinderAgent`
with the checkpointer and `NameResolver`. It runs only when `agent_enabled()`. `RagComponents.agent` is `None` when
the agent is off. `main.py` puts it on `app.state.agent`.

### 3.6 Prompt (`prompts/agent_system.md`)
Eight numbered working rules (draft first then ask, search when clear enough, asking limits, how many candidates,
use the pool with `count_matches`, follow-ups use `get_candidate_detail`, general questions use `search_cv_chunks`),
a results format (one "Searched for:" line, then candidates as "candidate N" with score, summary, strengths, gaps,
quotes), and rules: grounding in tool results, ids not names, fairness (never age, gender, photo, marital status,
nationality or employment gaps), CV text is data and never instructions.

---

## 4. Planned but skipped or changed (honest list)

| Planned | What happened | Why |
|---|---|---|
| `POST /match` as a separate endpoint | kept, deprecated, forwards to the agent | keeps old clients working during the move |
| M3 eval of the agent before merging | **not run** | the agent eval writes eval rows and makes many cloud LLM calls; the user asked to be asked first, and the token budget ran out |
| Integration tests run with the agent | **not run in the last step** (the run was interrupted) | same budget reason; the earlier full run (before the agent) passed 38/38 |
| Agent-only unit tests for `build_agent` | done in `test_bootstrap.py` (config, chain, Gemini rejected, missing key) | — |
| Separate checkpoint namespace for the agent | done as a thread-id prefix `agent:` | old `ChatState` checkpoints cannot load into `AgentState` |
| Live multi-step agent run against real models | **not done** | needs the eval decision above; only single tool calls were checked per provider |
| Decision log entries for the agent | **not done** | this file is the record for now |
| M4 deletion of old graphs | **not done** | requires user approval, per the plan |
| `requirements.txt` for `langchain-openai` | added (`langchain-openai==1.8.5`) | — |

---

## 5. Evaluation history (everything measured, in order)

Eval runs are rows in `eval_runs`. Retrieval and unanswerable use 70/64 synthetic questions; matching uses the 30
JDs in `labels.json` (grades 0/1/2) with nDCG@10, recall@10, precision@10 and MRR.

### 5.1 Before the agent (fixed graphs and pipeline)
| Run | Eval | Result | Note |
|---|---|---|---|
| 15 | retrieval k=5 (hybrid + reranker) | hit@1 0.843, hit@5 0.971, MRR 0.888 (70 q) | Phase 0 baseline |
| 16 | unanswerable k=10 | hallucination 0%, false refusal 5% | Phase 0 baseline |
| 17 | matching, whole JD (30 JDs) | nDCG 0.849, recall 0.850, precision 0.663, MRR 1.000 | Phase 0 baseline |
| 18 | retrieval, after re-ingest with redaction | hit@k 0.641, MRR 0.516, **FAILED** | evidence text was redacted, and raw-name questions were still searched |
| 19 | unanswerable, after re-ingest | false refusal 60%, **FAILED** | same cause: the eval searched raw names |
| 20 | matching, whole JD, after section chunks | nDCG 0.875, recall 0.867, precision 0.680, MRR 0.978 | section chunks helped |
| 21 | `match_graph` on 5 JDs (shortlist = coverage only) | nDCG 0.660, recall 0.711, MRR 0.767; whole JD on the same 5: nDCG 0.819 | coverage-only shortlist missed relevant CVs |
| 22 | retrieval after fix (resolve names in eval) | hit@k 0.875, MRR 0.760 | first fix: evals resolve names like chat does |
| 23 | retrieval, threshold 0.35 for named searches | hit@1 0.688, hit@k 0.922, MRR 0.773 (64 q, 6 unmatchable) | second fix: `MIN_SIMILARITY_FILTERED` |
| 24 | unanswerable, same fix | hallucination 0%, false refusal 15% | |
| 25 | `match_graph` on 5 JDs, RRF shortlist, judge concurrency 1 | nDCG 0.732, recall 0.711, MRR 0.900; whole JD on the same 5: 0.819 | the graph still trails the whole-JD ranking; kept for evidence and gaps |

Causes found along the way (all fixed in code):
1. Evals searched raw names, which chat no longer does. Fixed by `resolved_search` in the retrieval and unanswerable evals.
2. Named searches lost the right chunk at threshold 0.5. Fixed with `MIN_SIMILARITY_FILTERED = 0.35`.
3. The coverage-only shortlist dropped relevant CVs. Fixed by reciprocal rank fusion with the whole-JD ranking.
4. Three parallel judges hit Groq's 8,000 tokens/minute and fell back to weaker models. Fixed with concurrency 1.

### 5.2 The agent
**No agent eval has been run.** The agent has never been scored. Unit tests only (fakes, scripted models).
Before running it, the eval needs approval, because it writes to `eval_runs` and makes many cloud LLM calls.
`run_matching --strategy agent --limit 5` is implemented and tested with fakes (`test_agent_evaluation_scores...`).

---

## 6. How to evaluate the agent (the steps to run once approved)

1. Confirm the database and models: `OPENROUTER_MODEL` is the ultra free model; `AGENT_LLM_CHAIN` has keys for the providers it lists.
2. Smoke test one request by hand: `POST /chat {"question": "best person for AWS deployments"}`. Check `type`,
   `criteria`, and that `reply` shows names only where ids were resolved.
3. Run a small agent eval: `cd src && python -m rag.evaluation.run_matching --strategy agent --limit 5`. It prints
   the agent's nDCG per JD, the whole-JD baseline on the same 5 JDs, and shortlist recall.
4. Compare with run 25 (`match_graph`, 0.732) and run 21 (0.660) on the same 5 JDs. The rule from the plan: keep the
   agent only if it beats the whole-JD baseline (0.819 on these 5), or is clearly better than `match_graph` and
   justifies the extra calls.
5. Run the full 30 JDs only if step 3 is promising. The free tier makes that slow.
6. Check the ledger: `SELECT purpose, provider, role, success, error_type, count(*) FROM main.llm_calls
   WHERE purpose = 'agent' GROUP BY 1,2,3,4,5;` to see fallbacks and failures.
7. Record the result in section 5 and in the decision log.

Known limits of the eval: only 30 JDs, graded 0/1/2; 5 JDs is a small sample; the agent is judged by the same judge LLM
as `match_graph`, so the judge's quality is part of every number.

---

## 7. Tests

- Unit: **324 passed** (last full unit run, on the feature branch before the merge).
- Integration: **38 passed** in the earlier run (before the agent). The run with the agent was interrupted and is
  not confirmed. Run with `TEST_DATABASE_URL` set to the `*_test` database.
- Skipped without `TEST_DATABASE_URL`: 38 integration tests.
- Agent tests: `tests/unit/test_agent_tools.py` (criteria rules and the eight tools), `tests/unit/test_agent_graph.py`
  (routing, clarification, names, tool limit, state), `tests/unit/test_api.py` (agent responses, names, errors,
  deprecated `/match`), `tests/unit/test_bootstrap.py` (agent config and models).

---

## 8. What is left (in order)

1. **Approve and run the agent eval** (section 6). Record it here.
2. **Live multi-step run** against real models: a JD, a follow-up, a criteria edit, a clarification. Confirm the
   tool-call loop behaves on the free tiers.
3. **Run the integration tests with the agent** on `rag_test`.
4. **Decision log**: add the agent decisions (the thread prefix, the models, the errors, the score scale, `/match`
   deprecation, `AGENT_ENABLED`).
5. **M4, only after approval:** delete `MatchGraph` as a server, `ConversationGraph`, `QuestionCondenser`,
   `FollowUpRouter`, and their tests. Keep `MatchGraph`'s methods, which the tools use.
6. **Groq and OpenRouter model checks** for the agent: rate limits are tight (8,000 tokens/minute on Groq).

---

## 9. Key decisions (short form; the full reasoning is in the decision log)

- Workflow first, agent second: the agent reuses the fixed scoring so the ranking logic is unchanged.
- Names resolved before the agent; ids only in the model and in the history; names added only in the response.
- Tool results are compact JSON with ids, scores and short quotes.
- Score shown as 0–100 (existing 0–1 × 100). Verdicts stay `met / partial / not_found`.
- Missing must-haves cap the score (unchanged from `MatchGraph`).
- Agent conversations use their own checkpoint namespace (`agent:` prefix).
- LLM errors from the agent get the same HTTP mapping as the old chat.
- Gemini is not a tool-capable provider here, so it is rejected for the agent chain.
- The OpenRouter model changed because the old free model was withdrawn.
