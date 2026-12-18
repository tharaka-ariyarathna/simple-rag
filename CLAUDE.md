# Simple RAG / Skill Finder

For the Skill Finder agent (status, implementation, evals, next steps) read `docs/skill-finder.md`.
Read `PROJECT_CONTEXT.md` first: it describes the whole project (ingestion, retrieval, chat, matching, PII rules,
evals, tests, how to run). Section 16 covers the **Skill Finder agent** (agentic version of /chat and /match).
The agent migration plan is in `docs/agentic-migration-map.md`; its prompt is `prompts/agent_system.md`.

Working rules: never commit or push unless asked; ask before evals or downloads that write to the user's database
or are large; never echo API keys; integration tests only on a database whose name ends in `_test`; plan before
implementing; keep the "Simple RAG decision log" doc (https://claude.ai/artifact/EBCgHuBKsA4SXvfevnKeYm) updated with
each agreed decision.
