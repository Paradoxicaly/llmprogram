"""Expose an LLMProgram as an async LangChain tool."""

from typing import Any

from langchain_core.tools import StructuredTool, ToolException

from llmprogram.LLMProgram import LLMProgram, LLMValidationError


def as_langchain_tool(
    program: LLMProgram, name: str | None = None, description: str | None = None
) -> StructuredTool:
    """Wrap a program without taking ownership of its client or cache."""

    async def run(**inputs: Any) -> dict[str, Any]:
        try:
            return await program(**inputs)
        except LLMValidationError as exc:
            raise ToolException(str(exc)) from exc

    # Passing JSON Schema directly preserves nested constraints and leaves
    # validation to the program, without coercing inputs or adding defaults.
    return StructuredTool(
        name=name or program.config["name"],
        description=description or program.config.get("description") or program.config["name"],
        args_schema=program.config["input_schema"],
        coroutine=run,
    )
