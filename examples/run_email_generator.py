import asyncio

from llmprogram import LLMProgram


async def main():
    # Make sure to set your OPENAI_API_KEY environment variable
    program = LLMProgram("examples/email_generator.yaml")
    # `from` is a Python keyword, so pass the inputs as an unpacked dict.
    inputs = {
        "to": "test@example.com",
        "from": "test@example.com",
        "purpose": "A meeting to discuss the new project.",
    }
    result = await program(**inputs)
    print(f"Subject: {result['subject']}")
    print(f"Body:\n{result['body']}")


if __name__ == "__main__":
    asyncio.run(main())
