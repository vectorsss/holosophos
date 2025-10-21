import logging
from typing import Optional, Sequence

from codearkt.codeact import CodeActAgent
from codearkt.prompt_storage import PromptStorage
from codearkt.llm import LLM

from holosophos.files import PROMPTS_DIR_PATH


NAME = "writer"
DESCRIPTION = """This team member is a technical writer that can create PDF papers/reports.
He has access to tools for composing and compiling LaTeX.
Ask him when you need to create PDF papers/reports with mathematical formulas, tables, and plots.
Important note: Any tasks related to PDF creation should be delegated to the writer agent.

The writer agent is specifically designed to handle:
- Writing technical texts with academic quality
- Including mathematical formulas and proofs
- Formatting technical documents following conference templates
- Creating reports with plots and tables
- Revising papers based on feedback (can optionally track changes with blue highlights)

When revising papers:
- Writer can use version suffixes (main.tex, main_v1.tex, main_v2.tex) to track revisions
- Can optionally add blue highlighting using LaTeX changes package
- Works directly in workdir/ using bash and text_editor tools
- No complex directory structures needed

Give him detailed instructions including:
- What changes to make
- Content from other agents (mathematician's proofs, mle_solver's results)
- Whether to track changes with blue highlighting (optional)
"""


def get_writer_agent(
    model: LLM,
    max_iterations: int,
    planning_interval: Optional[int],
    tools: Sequence[str],
    verbosity_level: int = logging.INFO,
) -> CodeActAgent:
    prompts = PromptStorage.load(PROMPTS_DIR_PATH / "writer.yaml")
    return CodeActAgent(
        name=NAME,
        description=DESCRIPTION,
        tool_names=tools,
        llm=model,
        max_iterations=max_iterations,
        planning_interval=planning_interval,
        prompts=prompts,
        verbosity_level=verbosity_level,
    )
