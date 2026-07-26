# `config/` — YAML crew definition (Demo 12)

These two files exist for one reason: **Demo 12** in `crewai_demo.py` shows the
YAML-driven project style that `crewai create crew` scaffolds, alongside the
code-first style used by Demos 1–11. Nothing else in the program reads them.

| File | What it declares |
|------|------------------|
| `agents.yaml` | Two agents — `researcher` and `writer` — each with `role`, `goal`, `backstory`. |
| `tasks.yaml` | Two tasks — `research_task` and `write_task` — with `description`, `expected_output`, the `agent` that runs them, and the `context` chain between them. |

## How they get loaded

The `@CrewBase` class in `crewai_demo.py` points at these paths and matches
entries **by key**:

```python
@CrewBase
class ReportCrew:
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    @agent
    def researcher(self) -> Agent:              # key must match agents.yaml
        return Agent(config=self.agents_config["researcher"], tools=[...])

    @task
    def research_task(self) -> Task:            # key must match tasks.yaml
        return Task(config=self.tasks_config["research_task"])
```

So the method name on the crew class **is** the YAML key. Rename one and you
must rename the other.

## Placeholders

`{topic}` in either file is interpolated from the inputs passed to
`kickoff(inputs={"topic": "..."})` at run time. Add a new placeholder to the
YAML and it is filled from the same inputs dict — no code change needed.

## Chaining and output

- `context: [research_task]` in `write_task` feeds the first task's output into
  the second as context.
- `output_file: output/brief_yaml.md` writes the final brief to disk. The
  `output/` directory is generated at run time and is gitignored.

## Editing these files

They are plain CrewAI config — safe to edit without touching Python. Common
changes:

- Reword a `goal` or `backstory` to change agent behavior.
- Tighten an `expected_output` to constrain the shape of the result.
- Add a third agent/task pair — remember to add the matching `@agent` / `@task`
  method in `crewai_demo.py` and list the task in the `@crew` assembly.

The `>` after each key is YAML block scalar syntax: it folds the indented lines
into a single string, which keeps long prompts readable.
