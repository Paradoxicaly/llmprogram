import pytest

pytest.importorskip("langchain_core")
from langchain_core.tools import StructuredTool, ToolException  # noqa: E402

from llmprogram.integrations.langchain import as_langchain_tool  # noqa: E402


async def test_tool_schema_and_output(llm_program_with_mocks):
    program = llm_program_with_mocks
    schema = program.config["input_schema"]
    schema["properties"]["limit"] = {"type": "integer", "minimum": 1}
    tool = as_langchain_tool(program)
    assert isinstance(tool, StructuredTool)
    assert tool.name == program.config["name"]
    assert tool.description == program.config["description"]
    assert tool.args_schema == schema
    assert tool.args["limit"]["minimum"] == 1

    result = await tool.ainvoke({"text": "hello"})
    assert result["result"] == "processed text"
    assert result["log_id"]
    program.client.chat.completions.create.assert_awaited_once()


@pytest.mark.parametrize("inputs", [{}, {"text": 42}, {"text": "hello", "limit": 0}])
async def test_invalid_inputs(llm_program_with_mocks, inputs):
    program = llm_program_with_mocks
    program.config["input_schema"]["properties"]["limit"] = {"type": "integer", "minimum": 1}
    tool = as_langchain_tool(program, name="process", description="Process text")
    assert tool.name == "process"
    assert tool.description == "Process text"
    with pytest.raises(ToolException, match="Input validation failed"):
        await tool.ainvoke(inputs)
    program.client.chat.completions.create.assert_not_called()
