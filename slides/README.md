# `slides/` — presentation deck

Teaching material that accompanies `crewai_demo.py`.

| File | Description |
|------|-------------|
| `crewai_bedrock_demo.pdf` | Slide deck for the *CrewAI Foundations* walkthrough — the 12 demos, run against Claude on AWS Bedrock. |

## How the deck maps to the code

The deck follows the same order as the demo runner, so a session can alternate
between a slide and a live run:

```bash
python crewai_demo.py --list    # the 12 demos, numbered
python crewai_demo.py 5         # run the one on screen
python crewai_demo.py 1-6       # run a block
```

See the table in the [root README](../README.md) for which CrewAI aspect each
numbered demo covers.

## Build intermediates

Only the final deliverable (the `.pdf`, plus any `.pptx`) is tracked. The
`.gitignore` deliberately excludes the intermediate sources that a Marp/pandoc
render pipeline drops here:

```
slides/*.build.md
slides/*.pandoc.md
slides/*.marp.md
slides/assets/
```

If you regenerate the deck, commit the rendered output — not the scratch files.
