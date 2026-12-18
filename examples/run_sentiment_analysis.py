import asyncio

from llmprogram import LLMProgram


async def main():
    # Make sure to set your OPENAI_API_KEY environment variable
    program = LLMProgram("examples/sentiment_analysis.yaml")
    result = await program(text="I love this new product! It is amazing.")
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
