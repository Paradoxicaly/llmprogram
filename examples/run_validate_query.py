import asyncio
import datetime

from llmprogram import LLMProgram


async def main():
    # Make sure to set your OPENAI_API_KEY environment variable
    program = LLMProgram("examples/validate_query.yaml")
    result = await program(
        query="What are the best restaurants in New York City?",
        current_time=datetime.datetime.now().isoformat(),
    )
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
