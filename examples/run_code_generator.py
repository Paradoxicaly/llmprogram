import asyncio

from llmprogram import LLMProgram


async def main():
    # Make sure to set your OPENAI_API_KEY environment variable
    program = LLMProgram("examples/code_generator.yaml")
    result = await program(
        description="Create a function that takes a list of integers and returns the sum of all the even numbers in the list."
    )
    print(result["code"])


if __name__ == "__main__":
    asyncio.run(main())
