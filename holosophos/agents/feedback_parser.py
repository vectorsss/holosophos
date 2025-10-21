import logging
from typing import Optional, Sequence

from codearkt.codeact import CodeActAgent
from codearkt.prompt_storage import PromptStorage
from codearkt.llm import LLM

from holosophos.files import PROMPTS_DIR_PATH


NAME = "feedback_parser"
DESCRIPTION = """This team member parses user feedback into structured actionable format.
He takes free-form user comments about a paper and converts them to structured JSON feedback.
He categorizes issues (theory/experiments/writing/literature/reproducibility) and assigns them to appropriate agents.
Returns the same JSON format as the reviewer agent for compatibility with the revision pipeline.

The feedback_parser is specifically designed to:
- Parse natural language user comments
- Identify distinct issues and categorize them
- Determine severity levels (critical/major/minor)
- Assign each issue to the correct agent (mathematician/mle_solver/writer/librarian)
- Extract specific locations (section numbers, figure references)
- Formulate clear, actionable suggestions

Important note: This agent enables user-driven revision cycles after automatic agent revisions are complete.
Give him the user's raw feedback text as input."""


def get_feedback_parser_agent(
    model: LLM,
    max_iterations: int,
    planning_interval: Optional[int],
    tools: Sequence[str],
    verbosity_level: int = logging.INFO,
) -> CodeActAgent:
    prompts = PromptStorage.load(PROMPTS_DIR_PATH / "feedback_parser.yaml")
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
