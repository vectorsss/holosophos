import logging
from typing import Optional, Sequence

from codearkt.codeact import CodeActAgent
from codearkt.prompt_storage import PromptStorage
from codearkt.llm import LLM

from holosophos.files import PROMPTS_DIR_PATH


NAME = "mathematician"
DESCRIPTION = """This team member is an expert mathematician who specializes in formal proofs and theoretical analysis.
He has access to symbolic computation tools and mathematical literature databases.
Ask him when you need:
- Formal mathematical proofs for theorems, lemmas, or propositions
- Verification of theoretical claims and convergence properties
- Derivation of mathematical bounds and complexity analysis
- Symbolic computation and algebraic manipulation
- Search for related theorems and mathematical literature

Important note: Any tasks requiring rigorous mathematical proofs should be delegated to this agent.

The mathematician agent is specifically designed to handle:
- Constructing formal proofs with logical rigor
- Verifying mathematical correctness of claims
- Finding counterexamples to disprove conjectures
- Symbolic computation using computer algebra systems
- Searching mathematical databases (MathSciNet, zbMATH, ProofWiki)
- Citing relevant mathematical theorems and prior work

When providing proofs, the mathematician:
- Uses precise mathematical notation
- Structures proofs with clear assumptions and logical steps
- Cites relevant lemmas, theorems, and prior results
- Provides both formal and intuitive explanations
- Validates all mathematical claims rigorously

Give him detailed instructions including:
- The theorem/claim to prove
- All assumptions and constraints
- Context from the paper (definitions, notation)
- Desired level of formality
- Whether to search for related results in literature
"""


def get_mathematician_agent(
    model: LLM,
    max_iterations: int,
    planning_interval: Optional[int],
    tools: Sequence[str],
    verbosity_level: int = logging.INFO,
) -> CodeActAgent:
    prompts = PromptStorage.load(PROMPTS_DIR_PATH / "mathematician.yaml")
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
