#!/usr/bin/env python3
"""Example script demonstrating the question answerer program."""

import asyncio
from pathlib import Path

from llmprogram import LLMProgram


async def main():
    """Run the question answerer example."""
    # Path to the program YAML file
    program_path = Path(__file__).parent / "question_answerer.yaml"

    # Example context and questions
    context = """
    The Amazon rainforest, often called the "lungs of the Earth," covers approximately 6.7 million
    square kilometers across nine South American countries, with about 60% located in Brazil.
    This vast ecosystem is home to an estimated 390 billion individual trees representing over
    16,000 species. The rainforest plays a crucial role in global climate regulation by absorbing
    approximately 2.2 billion tons of carbon dioxide annually and producing about 20% of the
    world's oxygen.

    The Amazon is also incredibly biodiverse, containing roughly 10% of all known species on Earth.
    Scientists have identified over 40,000 plant species, 2.5 million insect species, over 2,000
    bird species, and more than 430 mammal species. Many of these species are endemic to the region
    and found nowhere else on Earth.

    However, the Amazon faces significant threats from deforestation, primarily driven by cattle
    ranching (responsible for about 80% of deforestation), soy farming, logging, and mining
    activities. Between 1970 and 2020, approximately 17% of the original Amazon rainforest has
    been lost. The rate of deforestation peaked in the 1990s and early 2000s but has fluctuated
    in recent years, with 2021 seeing an increase to 13,038 square kilometers of forest lost.

    Conservation efforts include the establishment of protected areas, indigenous reserves, and
    international agreements like the Amazon Cooperation Treaty. Indigenous communities, who
    have lived in the Amazon for thousands of years, are considered key to its preservation,
    as areas under indigenous control show significantly lower deforestation rates.
    """

    questions = [
        {
            "question": "How much carbon dioxide does the Amazon rainforest absorb annually?",
            "style": "brief",
        },
        {"question": "What are the main causes of Amazon deforestation?", "style": "bullet_points"},
        {"question": "How many tree species are found in the Amazon?", "style": "detailed"},
        {"question": "What is the population of jaguars in the Amazon?", "style": "detailed"},
    ]

    print("🔄 Initializing question answerer...")

    try:
        async with LLMProgram(str(program_path)) as program:
            print("❓ Processing questions about the Amazon rainforest...\n")

            for i, q_data in enumerate(questions, 1):
                print(f"{'='*60}")
                print(f"QUESTION {i}: {q_data['question']}")
                print(f"{'='*60}")

                result = await program(
                    question=q_data["question"], context=context, answer_style=q_data["style"]
                )

                # Display answer
                print("\n📝 Answer:")
                print(f"   {result['answer']}")

                # Display confidence and answerability
                confidence_emoji = (
                    "🟢"
                    if result["confidence"] > 0.8
                    else "🟡" if result["confidence"] > 0.5 else "🔴"
                )
                answerable_emoji = "✅" if result["answerable"] else "❌"

                print("\n📊 Assessment:")
                print(f"   {answerable_emoji} Answerable: {result['answerable']}")
                print(f"   {confidence_emoji} Confidence: {result['confidence']:.1%}")

                # Display citations
                if result.get("citations"):
                    print("\n📚 Citations:")
                    for j, citation in enumerate(result["citations"], 1):
                        print(f"   {j}. \"{citation['quote']}\"")
                        if citation.get("relevance"):
                            print(f"      → {citation['relevance']}")

                # Display limitations
                if result.get("limitations"):
                    print("\n⚠️  Limitations:")
                    print(f"   {result['limitations']}")

                # Display related information
                if result.get("related_info"):
                    print("\n💡 Related Information:")
                    for info in result["related_info"]:
                        print(f"   • {info}")

                print()  # Add spacing between questions

            # Get program metrics
            metrics = program.get_metrics()
            print("⚡ Performance Summary:")
            print(f"   Total questions answered: {metrics['total_calls']}")
            print(f"   Cache hits: {metrics['cache_hits']}")
            print(f"   Average response time: {metrics['avg_response_time']:.2f}s")

    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    print("\n✅ Question answering completed successfully!")
    return 0


if __name__ == "__main__":
    exit(asyncio.run(main()))
