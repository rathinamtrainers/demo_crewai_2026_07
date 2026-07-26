"""
============================================================================
 crewai_demo.py  —  ONE program that demonstrates every core aspect of CrewAI
============================================================================

CrewAI is a framework for building teams ("crews") of role-playing AI agents
that collaborate to finish a task. This single file exercises the whole core
surface of the framework, one labeled DEMO at a time:

    DEMO 1  LLM configuration            -> the `LLM` class, provider selection
    DEMO 2  Custom tools                 -> BaseTool subclass + @tool decorator
    DEMO 3  Agents (in code)             -> role/goal/backstory + full param set
    DEMO 4  A single agent via kickoff() -> use one agent without a crew
    DEMO 5  Tasks + structured output    -> Pydantic output, context chaining
    DEMO 6  Guardrails                   -> validate/repair a task's output
    DEMO 7  Crew (sequential process)    -> assemble + kickoff, read CrewOutput
    DEMO 8  Crew callbacks               -> before_kickoff / after_kickoff
    DEMO 9  kickoff_for_each()           -> fan a crew over many inputs
    DEMO 10 Hierarchical process         -> a manager agent delegates work
    DEMO 11 Collaboration / delegation   -> agents ask each other for help
    DEMO 12 YAML-configured crew         -> the @CrewBase decorator style

Run everything:            python crewai_demo.py
Run one demo:              python crewai_demo.py 5
Run a range:               python crewai_demo.py 1-6
List the demos:            python crewai_demo.py --list

Each demo is small and self-contained so total LLM usage stays a few cents.
Set your provider key in a .env file first (see .env.example / README.md).
----------------------------------------------------------------------------
"""

from __future__ import annotations

import os
import sys
from typing import Any, List, Tuple, Type

# --------------------------------------------------------------------------
# Environment / dependency bootstrapping
# --------------------------------------------------------------------------
try:
    from dotenv import load_dotenv

    load_dotenv()  # read a local .env so API keys are available
except ImportError:
    pass  # python-dotenv is optional; env vars can be exported manually

try:
    from crewai import LLM, Agent, Task, Crew, Process
    from crewai.project import CrewBase, agent, task, crew, before_kickoff, after_kickoff
    from crewai.tools import BaseTool, tool
    from pydantic import BaseModel, Field
except ImportError:
    sys.exit(
        "\nCrewAI is not installed in this environment.\n"
        "Install it first:\n\n"
        "    pip install -r requirements.txt\n"
        "    #  (or:  uv pip install crewai crewai-tools python-dotenv)\n"
    )


# ==========================================================================
#  Shared helpers
# ==========================================================================
def banner(title: str) -> None:
    line = "=" * 74
    print(f"\n{line}\n  {title}\n{line}")


def require_api_key() -> None:
    """Fail early with a friendly message if no usable LLM credential is present."""
    model = os.getenv("MODEL", "")
    # AWS Bedrock: credentials come from the AWS CLI / instance role, not an env
    # key. If the model targets Bedrock, trust the ambient AWS config.
    if model.startswith("bedrock/"):
        return
    known_keys = (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
    )
    if not any(os.getenv(k) for k in known_keys) and not os.getenv("OPENAI_API_BASE"):
        sys.exit(
            "\nNo LLM provider credential found.\n"
            "Set one in a .env file (see .env.example). For example:\n\n"
            "    #  AWS Bedrock (uses your AWS CLI credentials):\n"
            "    MODEL=bedrock/us.anthropic.claude-haiku-4-5-20251001-v1:0\n"
            "    AWS_REGION_NAME=us-east-1\n\n"
            "    #  or a hosted key:\n"
            "    OPENAI_API_KEY=sk-...   # with MODEL=openai/gpt-4o-mini\n\n"
            "    #  or a local model (Ollama):\n"
            "    MODEL=ollama/llama3.1   # with OPENAI_API_BASE=http://localhost:11434\n"
        )


# ==========================================================================
#  DEMO 1 — LLM configuration (the `LLM` class / provider selection)
# ==========================================================================
def build_llm() -> "LLM":
    """
    CrewAI talks to models through the LiteLLM-backed `LLM` class. The model
    string is "<provider>/<model>", e.g. openai/gpt-4o-mini, anthropic/claude-...,
    gemini/gemini-1.5-flash, groq/llama-3.1-8b-instant, ollama/llama3.1.

    We read it from the MODEL env var so every demo shares one cheap model.
    """
    model = os.getenv("MODEL", "openai/gpt-4o-mini")
    return LLM(
        model=model,
        temperature=0.3,   # low temp -> stable, repeatable demo output
        # max_tokens, top_p, stop, timeout, etc. are all configurable here.
    )


def demo_01_llm() -> None:
    banner("DEMO 1 — LLM configuration (the `LLM` class)")
    llm = build_llm()
    print(f"Configured model : {llm.model}")
    print(f"Temperature      : {llm.temperature}")
    # `LLM` can also be called directly for a raw completion, no agent needed:
    reply = llm.call("In one short sentence, what is a multi-agent system?")
    print(f"\nDirect llm.call() reply:\n  {reply.strip()}")


# ==========================================================================
#  DEMO 2 — Custom tools (BaseTool subclass + @tool decorator)
# ==========================================================================
# --- 2a. A tool authored as a BaseTool subclass, with a typed args schema ---
class WordCountInput(BaseModel):
    text: str = Field(..., description="The text whose words should be counted.")


class WordCountTool(BaseTool):
    name: str = "word_counter"
    description: str = "Count the number of words in a piece of text."
    args_schema: Type[BaseModel] = WordCountInput

    def _run(self, text: str) -> str:
        return f"The text contains {len(text.split())} words."


# --- 2b. A tool authored with the lightweight @tool decorator ---------------
@tool("headline_maker")
def headline_maker(topic: str) -> str:
    """Turn a topic into an ALL-CAPS newspaper-style headline."""
    return f"BREAKING: {topic.strip().upper()} CHANGES EVERYTHING"


# --- 2c. A tiny in-memory "knowledge base" tool (no external API needed) -----
_MINI_KB = {
    "crewai": "CrewAI is an open-source Python framework for orchestrating "
    "role-playing, autonomous AI agents into collaborating crews.",
    "agent": "In CrewAI an Agent has a role, a goal, a backstory, an LLM, and "
    "optional tools; it reasons and acts to complete assigned tasks.",
    "task": "A Task is a unit of work with a description and expected_output, "
    "assigned to an agent, optionally chained via context.",
}


class KBSearchInput(BaseModel):
    keyword: str = Field(..., description="A single keyword to look up.")


class KnowledgeBaseTool(BaseTool):
    name: str = "kb_search"
    description: str = (
        "Look up a keyword in the internal CrewAI knowledge base and return a "
        "short factual definition. Keywords: crewai, agent, task."
    )
    args_schema: Type[BaseModel] = KBSearchInput

    def _run(self, keyword: str) -> str:
        return _MINI_KB.get(
            keyword.strip().lower(), f"No knowledge-base entry for '{keyword}'."
        )


def demo_02_tools() -> None:
    banner("DEMO 2 — Custom tools (BaseTool + @tool decorator)")
    wc = WordCountTool()
    print("BaseTool subclass  :", wc.run(text="one two three four"))
    print("@tool decorator    :", headline_maker.run(topic="local model runs a crew"))
    print("Knowledge-base tool:", KnowledgeBaseTool().run(keyword="agent"))


# ==========================================================================
#  DEMO 3 — Agents in code (role / goal / backstory + full parameter set)
# ==========================================================================
def make_researcher(llm: "LLM") -> "Agent":
    return Agent(
        role="Senior Research Analyst",
        goal="Find accurate, concise facts about {topic} and cite what you used.",
        backstory=(
            "You are a meticulous analyst who prefers verified facts over "
            "speculation and always keeps notes tight and skimmable."
        ),
        llm=llm,
        tools=[KnowledgeBaseTool()],
        # ---- execution-control parameters (the ones the course highlights) ----
        allow_delegation=False,      # can this agent hand work to teammates?
        max_iter=8,                  # max reasoning loops before it must answer
        max_rpm=30,                  # throttle requests-per-minute to the LLM
        cache=True,                  # cache tool results within a run
        respect_context_window=True, # auto-summarize if context gets too big
        verbose=True,                # print the agent's thinking to the console
    )


def make_writer(llm: "LLM") -> "Agent":
    return Agent(
        role="Technical Writer",
        goal="Turn research notes about {topic} into a crisp, structured brief.",
        backstory=(
            "You are an editor who values clarity, short sentences, and a strong "
            "lead. You never pad; every line earns its place."
        ),
        llm=llm,
        tools=[WordCountTool()],
        allow_delegation=False,
        verbose=True,
    )


def demo_03_agents() -> None:
    banner("DEMO 3 — Agents in code (role / goal / backstory + parameters)")
    llm = build_llm()
    for a in (make_researcher(llm), make_writer(llm)):
        print(f"\n• role            : {a.role}")
        print(f"  goal            : {a.goal}")
        print(f"  tools           : {[t.name for t in a.tools]}")
        print(f"  allow_delegation: {a.allow_delegation}")


# ==========================================================================
#  DEMO 4 — Using ONE agent directly via kickoff() (no crew needed)
# ==========================================================================
def demo_04_agent_kickoff() -> None:
    banner("DEMO 4 — A single agent via Agent.kickoff() (no crew)")
    require_api_key()
    researcher = make_researcher(build_llm())
    # An agent can be run on its own with a plain message — returns LiteAgentOutput.
    out = researcher.kickoff(
        "Use your kb_search tool to define 'crewai', then summarize it in one line."
    )
    print("\nLiteAgentOutput.raw:\n ", out.raw.strip())


# ==========================================================================
#  DEMO 5 — Tasks + structured (Pydantic) output + context chaining
# ==========================================================================
class ResearchBrief(BaseModel):
    """The validated shape we force the final task to produce."""

    topic: str = Field(..., description="The subject of the brief.")
    summary: str = Field(..., description="A 2-3 sentence executive summary.")
    key_points: List[str] = Field(..., description="3-5 bullet takeaways.")
    word_count: int = Field(..., description="Approx word count of the summary.")


def build_research_tasks(researcher: "Agent", writer: "Agent") -> Tuple["Task", "Task"]:
    research_task = Task(
        description=(
            "Research the topic '{topic}'. Use the kb_search tool for any core "
            "CrewAI terms. Produce 3-5 tight factual notes."
        ),
        expected_output="A short bulleted list of 3-5 factual notes about {topic}.",
        agent=researcher,
    )

    write_task = Task(
        description=(
            "Using ONLY the research notes provided as context, write a brief "
            "about '{topic}'. Keep the summary to 2-3 sentences."
        ),
        expected_output="A structured research brief matching the schema.",
        agent=writer,
        context=[research_task],        # <-- chain: notes flow in as context
        output_pydantic=ResearchBrief,  # <-- force validated structured output
        output_file="output/brief.md",  # <-- also save the result to disk
        create_directory=True,
        markdown=True,
    )
    return research_task, write_task


def demo_05_tasks_structured() -> None:
    banner("DEMO 5 — Tasks, structured Pydantic output, context chaining")
    require_api_key()
    llm = build_llm()
    researcher, writer = make_researcher(llm), make_writer(llm)
    research_task, write_task = build_research_tasks(researcher, writer)

    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, write_task],
        process=Process.sequential,
        verbose=True,
    )
    result = crew.kickoff(inputs={"topic": "CrewAI agents"})

    brief: ResearchBrief = result.pydantic  # typed, validated object
    print("\n--- Parsed ResearchBrief (Pydantic) ---")
    print("topic      :", brief.topic)
    print("summary    :", brief.summary)
    print("key_points :")
    for p in brief.key_points:
        print("   -", p)
    print("Saved to   : output/brief.md")


# ==========================================================================
#  DEMO 6 — Guardrails (validate / repair a task's output before accepting it)
# ==========================================================================
def max_length_guardrail(output):
    """
    A function-based guardrail. CrewAI passes it the task output; it returns
    (True, cleaned_value) to accept, or (False, feedback) to make the agent
    retry with that feedback. Here we cap the answer at 40 words.

    Note: a guardrail may be annotated `-> Tuple[bool, Any]`, but because this
    file uses `from __future__ import annotations` every annotation becomes a
    string, which CrewAI's validator rejects — so we leave it unannotated.
    """
    text = getattr(output, "raw", str(output)).strip()
    words = text.split()
    if len(words) > 40:
        return (False, f"Too long ({len(words)} words). Rewrite in 40 words or fewer.")
    return (True, text)


def demo_06_guardrails() -> None:
    banner("DEMO 6 — Guardrails (auto-validate & retry task output)")
    require_api_key()
    llm = build_llm()
    writer = make_writer(llm)

    task = Task(
        description="Explain what a CrewAI 'Crew' is to a beginner.",
        expected_output="A short beginner-friendly explanation, 40 words max.",
        agent=writer,
        guardrail=max_length_guardrail,  # <-- runs after each attempt
        guardrail_max_retries=2,         # <-- retries allowed if it fails
    )
    crew = Crew(agents=[writer], tasks=[task], verbose=True)
    result = crew.kickoff()
    words = len(result.raw.split())
    print(f"\nGuardrail-approved output ({words} words):\n  {result.raw.strip()}")


# ==========================================================================
#  DEMO 7 — Crew, sequential process, reading CrewOutput
# ==========================================================================
def demo_07_crew_sequential() -> None:
    banner("DEMO 7 — Crew with the SEQUENTIAL process + CrewOutput")
    require_api_key()
    llm = build_llm()
    researcher, writer = make_researcher(llm), make_writer(llm)
    research_task, write_task = build_research_tasks(researcher, writer)

    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, write_task],
        process=Process.sequential,  # tasks run in listed order
        verbose=True,
    )
    result = crew.kickoff(inputs={"topic": "CrewAI tasks"})

    # --- CrewOutput exposes several views of the run -----------------------
    print("\n--- CrewOutput ---")
    print("raw (first 200 chars):", result.raw[:200].replace("\n", " "), "...")
    print("token usage          :", result.token_usage)
    print("per-task outputs     :", len(result.tasks_output), "tasks completed")


# ==========================================================================
#  DEMO 8 — Crew callbacks (before_kickoff / after_kickoff hooks)
# ==========================================================================
def demo_08_callbacks() -> None:
    banner("DEMO 8 — before_kickoff / after_kickoff callbacks")
    require_api_key()
    llm = build_llm()
    writer = make_writer(llm)
    task = Task(
        description="Give a one-sentence definition of an AI agent.",
        expected_output="One clear sentence.",
        agent=writer,
    )

    def before(inputs):
        print(">> before_kickoff — inputs received:", inputs)
        inputs["topic"] = inputs.get("topic", "AI agents")  # mutate/enrich inputs
        return inputs

    def after(output):
        print(">> after_kickoff — run finished, post-processing output")
        return output

    crew = Crew(
        agents=[writer],
        tasks=[task],
        before_kickoff_callbacks=[before],
        after_kickoff_callbacks=[after],
        verbose=False,
    )
    result = crew.kickoff(inputs={})
    print("Final:", result.raw.strip())


# ==========================================================================
#  DEMO 9 — kickoff_for_each() : run the same crew over many inputs
# ==========================================================================
def demo_09_for_each() -> None:
    banner("DEMO 9 — kickoff_for_each() over multiple inputs")
    require_api_key()
    llm = build_llm()
    researcher, writer = make_researcher(llm), make_writer(llm)
    research_task, write_task = build_research_tasks(researcher, writer)
    crew = Crew(
        agents=[researcher, writer],
        tasks=[research_task, write_task],
        process=Process.sequential,
        verbose=False,
    )
    topics = [{"topic": "CrewAI agents"}, {"topic": "CrewAI crews"}]
    results = crew.kickoff_for_each(inputs=topics)
    for inp, res in zip(topics, results):
        print(f"\n[{inp['topic']}] ->", res.pydantic.summary)


# ==========================================================================
#  DEMO 10 — Hierarchical process (a MANAGER agent plans & delegates)
# ==========================================================================
def demo_10_hierarchical() -> None:
    banner("DEMO 10 — HIERARCHICAL process (manager agent delegates)")
    require_api_key()
    llm = build_llm()
    researcher = make_researcher(llm)
    writer = make_writer(llm)

    # In a hierarchical crew you do NOT bind tasks to agents; the manager,
    # driven by manager_llm, decides who does what.
    goal_task = Task(
        description=(
            "Deliver a 3-sentence brief on '{topic}'. Have research gathered, "
            "then written up cleanly."
        ),
        expected_output="A polished 3-sentence brief about {topic}.",
    )
    crew = Crew(
        agents=[researcher, writer],
        tasks=[goal_task],
        process=Process.hierarchical,
        manager_llm=llm,  # the manager agent CrewAI auto-creates uses this LLM
        verbose=True,
    )
    result = crew.kickoff(inputs={"topic": "multi-agent collaboration"})
    print("\nManager-orchestrated result:\n ", result.raw.strip())


# ==========================================================================
#  DEMO 11 — Collaboration / delegation between peer agents
# ==========================================================================
def demo_11_collaboration() -> None:
    banner("DEMO 11 — Collaboration & delegation (allow_delegation=True)")
    require_api_key()
    llm = build_llm()
    # When allow_delegation=True, CrewAI auto-gives the agent "Delegate Work"
    # and "Ask Question" tools so it can consult teammates.
    writer = Agent(
        role="Lead Writer",
        goal="Produce an accurate one-paragraph explainer about {topic}.",
        backstory="You write well but you verify facts with specialists first.",
        llm=llm,
        allow_delegation=True,  # <-- may ask the expert below
        verbose=True,
    )
    expert = Agent(
        role="CrewAI Expert",
        goal="Answer factual questions about CrewAI precisely.",
        backstory="You know the CrewAI framework inside out.",
        llm=llm,
        tools=[KnowledgeBaseTool()],
        allow_delegation=False,
        verbose=True,
    )
    task = Task(
        description=(
            "Write one accurate paragraph about '{topic}'. If unsure of a fact, "
            "ask the CrewAI Expert before writing."
        ),
        expected_output="One accurate, well-written paragraph.",
        agent=writer,
    )
    crew = Crew(agents=[writer, expert], tasks=[task], verbose=True)
    result = crew.kickoff(inputs={"topic": "what a CrewAI agent is"})
    print("\nCollaborative result:\n ", result.raw.strip())


# ==========================================================================
#  DEMO 12 — YAML-configured crew via the @CrewBase decorator style
# ==========================================================================
@CrewBase
class ReportCrew:
    """
    This is the shape `crewai create crew` scaffolds: agents and tasks live in
    config/agents.yaml and config/tasks.yaml, and decorators wire them up. The
    {topic}-style placeholders in the YAML are filled from kickoff inputs.
    """

    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @before_kickoff
    def prep(self, inputs):
        print(">> @before_kickoff — preparing inputs:", inputs)
        return inputs

    @agent
    def researcher(self) -> "Agent":
        return Agent(config=self.agents_config["researcher"], llm=build_llm(),
                     tools=[KnowledgeBaseTool()], verbose=True)

    @agent
    def writer(self) -> "Agent":
        return Agent(config=self.agents_config["writer"], llm=build_llm(),
                     verbose=True)

    @task
    def research_task(self) -> "Task":
        return Task(config=self.tasks_config["research_task"])

    @task
    def write_task(self) -> "Task":
        return Task(config=self.tasks_config["write_task"], output_pydantic=ResearchBrief)

    @crew
    def crew(self) -> "Crew":
        return Crew(
            agents=self.agents,   # collected from the @agent methods
            tasks=self.tasks,     # collected from the @task methods
            process=Process.sequential,
            verbose=True,
        )

    @after_kickoff
    def done(self, output):
        print(">> @after_kickoff — crew finished")
        return output


def demo_12_yaml_crew() -> None:
    banner("DEMO 12 — YAML-configured crew (@CrewBase decorators)")
    require_api_key()
    result = ReportCrew().crew().kickoff(inputs={"topic": "CrewAI crews"})
    print("\nYAML-crew brief summary:\n ", result.pydantic.summary)


# ==========================================================================
#  Runner / CLI
# ==========================================================================
DEMOS = {
    1: ("LLM configuration", demo_01_llm),
    2: ("Custom tools", demo_02_tools),
    3: ("Agents in code", demo_03_agents),
    4: ("Single agent kickoff()", demo_04_agent_kickoff),
    5: ("Tasks + structured output", demo_05_tasks_structured),
    6: ("Guardrails", demo_06_guardrails),
    7: ("Crew (sequential)", demo_07_crew_sequential),
    8: ("Crew callbacks", demo_08_callbacks),
    9: ("kickoff_for_each()", demo_09_for_each),
    10: ("Hierarchical process", demo_10_hierarchical),
    11: ("Collaboration / delegation", demo_11_collaboration),
    12: ("YAML crew (@CrewBase)", demo_12_yaml_crew),
}


def parse_selection(arg: str) -> List[int]:
    if "-" in arg:
        lo, hi = arg.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(arg)]


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] in ("--list", "-l"):
        print("Available demos:")
        for n, (name, _) in DEMOS.items():
            print(f"  {n:>2}  {name}")
        return

    if args:
        selected = parse_selection(args[0])
    else:
        selected = list(DEMOS)  # run them all

    for n in selected:
        if n not in DEMOS:
            print(f"(skipping unknown demo {n})")
            continue
        try:
            DEMOS[n][1]()
        except SystemExit as e:
            print(e)  # friendly "missing key" style messages
            break
        except Exception as e:  # keep the tour going if one demo trips
            print(f"\n[DEMO {n} raised {type(e).__name__}: {e}]")

    banner("Done. You just toured the core of CrewAI in one program.")


if __name__ == "__main__":
    main()
