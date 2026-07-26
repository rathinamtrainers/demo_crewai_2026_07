# CrewAI — One Program, Every Core Feature (AWS Bedrock)

`crewai_demo.py` is a single, runnable program that demonstrates the whole core
surface of [CrewAI](https://docs.crewai.com) in 12 small, labeled demos. It maps
directly to the *CrewAI Foundations* curriculum (Agents · Tasks · Crews ·
Process · Tools · LLM config).

> **This copy is configured for AWS Bedrock.** The `.env` points `MODEL` at a
> Bedrock Claude inference profile and uses your AWS CLI credentials — no API
> key. The account's Bedrock **"Anthropic use case details"** form must be
> approved (Bedrock console → Model access), otherwise invocation returns
> `ResourceNotFoundException`. To run without Bedrock, switch `MODEL` in `.env`
> to an Ollama or hosted-key option (see `.env.example`).

## What it covers

| # | Demo | CrewAI aspect |
|---|------|---------------|
| 1 | LLM configuration | The `LLM` class, provider/model selection, direct `llm.call()` |
| 2 | Custom tools | `BaseTool` subclass + `@tool` decorator + typed `args_schema` |
| 3 | Agents in code | `role`/`goal`/`backstory` + `max_iter`, `max_rpm`, `cache`, `allow_delegation`, `respect_context_window` |
| 4 | Single agent | `Agent.kickoff()` — using one agent without a crew |
| 5 | Tasks + structured output | `expected_output`, `context` chaining, `output_pydantic`, `output_file` |
| 6 | Guardrails | Function-based `guardrail` + `guardrail_max_retries` (validate & retry) |
| 7 | Crew (sequential) | Assemble a `Crew`, `Process.sequential`, read `CrewOutput` (`raw`/`token_usage`/`tasks_output`) |
| 8 | Callbacks | `before_kickoff_callbacks` / `after_kickoff_callbacks` |
| 9 | Batch | `kickoff_for_each()` over multiple inputs |
| 10 | Hierarchical process | `Process.hierarchical` with a `manager_llm` manager agent |
| 11 | Collaboration | `allow_delegation=True` — agents ask each other for help |
| 12 | YAML crew | `@CrewBase` / `@agent` / `@task` / `@crew` reading `config/*.yaml` |

## Setup

```bash
git clone git@github.com:rathinamtrainers/demo_crewai_2026_07.git
cd demo_crewai_2026_07

# 1. Install (pip or uv)
pip install -r requirements.txt
#   or:  uv pip install -r requirements.txt

# 2. Add a provider key
cp .env.example .env
#   edit .env — set ONE provider key and the matching MODEL=

# 3. Run
python crewai_demo.py           # run all 12 demos
python crewai_demo.py --list    # list them
python crewai_demo.py 5         # run just demo 5
python crewai_demo.py 1-6       # run demos 1 through 6
```

Each demo is intentionally small, so a full run costs only a few cents of LLM
usage — or **$0** if you point `MODEL` at a local Ollama model (see `.env.example`).

## Notes

- **One program, on purpose.** Everything lives in `crewai_demo.py`; the
  `config/*.yaml` files exist only so Demo 12 can show the CLI-scaffolded,
  YAML-driven project style (`crewai create crew`).
- Structured results are validated with Pydantic and also written to
  `output/brief.md` (Demo 5) and `output/brief_yaml.md` (Demo 12).
- The runner isolates each demo: if one trips (e.g. a provider quirk), the tour
  continues with the next.
