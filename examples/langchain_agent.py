"""Run with OPENAI_API_KEY set. Both the agent and the program make API calls."""

import asyncio
from pathlib import Path

from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from llmprogram import LLMProgram
from llmprogram.integrations.langchain import as_langchain_tool


async def main() -> None:
    path = Path(__file__).with_name("sentiment_analysis.yaml")
    async with LLMProgram(str(path), enable_cache=False) as program:
        agent = create_react_agent(ChatOpenAI(model="gpt-4.1-mini"), [as_langchain_tool(program)])
        prompt = "Use sentiment_analysis to analyze this review: I loved the ending!"
        result = await agent.ainvoke({"messages": [("user", prompt)]})
        print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
