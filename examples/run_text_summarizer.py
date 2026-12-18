#!/usr/bin/env python3
"""Example script demonstrating the text summarizer program."""

import asyncio
from pathlib import Path

from llmprogram import LLMProgram


async def main():
    """Run the text summarizer example."""
    # Path to the program YAML file
    program_path = Path(__file__).parent / "text_summarizer.yaml"

    # Example text to summarize
    sample_text = """
    Climate change represents one of the most pressing challenges of our time, with far-reaching
    implications for ecosystems, human societies, and the global economy. The scientific consensus
    is clear: human activities, particularly the burning of fossil fuels and deforestation, are
    the primary drivers of current climate change. Temperature records show that the Earth's
    average temperature has risen by approximately 1.1 degrees Celsius since the late 19th century,
    with the most rapid warming occurring in recent decades. This warming trend is accompanied by
    a host of observable changes including melting ice sheets, rising sea levels, shifting weather
    patterns, and increased frequency of extreme weather events such as hurricanes, droughts, and
    heatwaves. The impacts are not uniformly distributed globally, with polar regions experiencing
    disproportionate warming and small island nations facing existential threats from sea-level rise.
    Addressing climate change requires unprecedented global cooperation and rapid transformation of
    energy systems, transportation, agriculture, and industrial processes. The Paris Agreement of 2015
    established a framework for international climate action, with countries committing to limit global
    warming to well below 2 degrees Celsius above pre-industrial levels. However, current national
    commitments fall short of what is needed to achieve these goals, highlighting the urgent need for
    enhanced ambition and action across all sectors of society.
    """

    print("🔄 Initializing text summarizer...")

    try:
        async with LLMProgram(str(program_path)) as program:
            print("📝 Summarizing text...")

            # Run the summarizer with custom max length
            result = await program(text=sample_text.strip(), max_length=150)

            print("\n" + "=" * 60)
            print("📊 SUMMARY RESULTS")
            print("=" * 60)

            print(f"\n📄 Summary ({result['word_count']} words):")
            print(f"   {result['summary']}")

            print("\n🎯 Key Points:")
            for i, point in enumerate(result["key_points"], 1):
                print(f"   {i}. {point}")

            print("\n📈 Statistics:")
            print(f"   Original length: ~{result['original_length']} words")
            print(f"   Summary length: {result['word_count']} words")
            print(
                f"   Compression ratio: {result['word_count']/result['original_length']*100:.1f}%"
            )

            # Get program metrics
            metrics = program.get_metrics()
            print("\n⚡ Performance:")
            print(f"   Total calls: {metrics['total_calls']}")
            print(f"   Cache hits: {metrics['cache_hits']}")
            print(f"   Avg response time: {metrics['avg_response_time']:.2f}s")

    except Exception as e:
        print(f"❌ Error: {e}")
        return 1

    print("\n✅ Text summarization completed successfully!")
    return 0


if __name__ == "__main__":
    exit(asyncio.run(main()))
