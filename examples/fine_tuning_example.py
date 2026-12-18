#!/usr/bin/env python3
"""
Multi-Provider Fine-tuning Examples

This script demonstrates how to use the llmprogram fine-tuning capabilities
across different providers including OpenAI, Together.ai, and others.
"""

import asyncio
import os
from pathlib import Path

from llmprogram.finetuning import (
    DatasetConfig,
    FineTuningManager,
    FineTuningMethod,
    FineTuningProvider,
    ModelConfig,
    OpenAIFineTuningProvider,
    TogetherAIFineTuningProvider,
    create_openai_fine_tuning_job,
    create_together_fine_tuning_job,
)


async def openai_fine_tuning_example():
    """Example: Fine-tune GPT-4o mini with OpenAI following their Model Optimization Guide."""

    print("🚀 OpenAI Fine-tuning Example")
    print("=" * 50)

    # Ensure API key is available
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ Please set OPENAI_API_KEY environment variable")
        return

    # Example dataset path (you would have your own dataset)
    dataset_path = "examples/datasets/sentiment_training.jsonl"

    # Method 1: Using convenience function
    print("\n📝 Method 1: Using convenience function")
    try:
        job = await create_openai_fine_tuning_job(
            api_key=api_key,
            base_model="gpt-4o-mini",
            dataset_path=dataset_path,
            learning_rate=0.0001,
            epochs=3,
            method=FineTuningMethod.SFT,
        )

        print(f"✅ Created fine-tuning job: {job.job_id}")
        print(f"   Status: {job.status.value}")
        print(f"   Provider: {job.provider.value}")

    except Exception as e:
        print(f"❌ Error: {str(e)}")

    # Method 2: Using full manager API
    print("\n🔧 Method 2: Using full manager API")
    try:
        manager = FineTuningManager()
        openai_provider = OpenAIFineTuningProvider(api_key)
        manager.register_provider(FineTuningProvider.OPENAI, openai_provider)

        # Configuration for GPT-4o mini with DPO method
        model_config = ModelConfig(
            base_model="gpt-4o-mini",
            provider=FineTuningProvider.OPENAI,
            method=FineTuningMethod.DPO,  # Direct Preference Optimization
            learning_rate=0.0001,
            epochs=3,
            batch_size=16,
            provider_config={"suffix": "sentiment-dpo-v1"},
        )

        dataset_config = DatasetConfig(file_path=dataset_path, format="jsonl", validation_split=0.1)

        job = await manager.create_fine_tuning_job(model_config, dataset_config)

        print(f"✅ Created DPO fine-tuning job: {job.job_id}")
        print(f"   Method: {job.model_config.method.value}")

        # Monitor job progress
        print("\n⏳ Monitoring job progress...")
        async for updated_job in manager.monitor_job(job.job_id, FineTuningProvider.OPENAI):
            print(f"   Status: {updated_job.status.value}")
            if updated_job.status.value in ["succeeded", "failed", "cancelled"]:
                break

    except Exception as e:
        print(f"❌ Error: {str(e)}")


async def together_ai_fine_tuning_example():
    """Example: Fine-tune Llama 3.1 with Together.ai using LoRA."""

    print("\n🚀 Together.ai Fine-tuning Example")
    print("=" * 50)

    # Ensure API key is available
    api_key = os.getenv("TOGETHER_API_KEY")
    if not api_key:
        print("❌ Please set TOGETHER_API_KEY environment variable")
        return

    dataset_path = "examples/datasets/conversation_training.jsonl"

    # Method 1: Using convenience function
    print("\n📝 Method 1: Using convenience function (LoRA)")
    try:
        job = await create_together_fine_tuning_job(
            api_key=api_key,
            base_model="meta-llama/Llama-3.1-8B",
            dataset_path=dataset_path,
            learning_rate=0.0001,
            epochs=3,
            method=FineTuningMethod.LORA,
            lora_rank=16,  # Higher rank for better quality
        )

        print(f"✅ Created LoRA fine-tuning job: {job.job_id}")
        print(f"   Base model: {job.model_config.base_model}")
        print(f"   Method: {job.model_config.method.value}")
        print(f"   LoRA rank: {job.model_config.lora_rank}")

    except Exception as e:
        print(f"❌ Error: {str(e)}")

    # Method 2: DPO training with custom configuration
    print("\n🔧 Method 2: DPO training with custom configuration")
    try:
        manager = FineTuningManager()
        together_provider = TogetherAIFineTuningProvider(api_key)
        manager.register_provider(FineTuningProvider.TOGETHER, together_provider)

        # Configuration for long-context DPO training
        model_config = ModelConfig(
            base_model="meta-llama/Llama-3.1-70B",
            provider=FineTuningProvider.TOGETHER,
            method=FineTuningMethod.DPO,
            learning_rate=0.00005,  # Lower LR for larger model
            epochs=2,
            batch_size=4,  # Smaller batch for 70B model
            provider_config={
                "max_sequence_length": 32768,  # Long context
                "gradient_accumulation_steps": 4,
            },
        )

        dataset_config = DatasetConfig(
            file_path=dataset_path,
            format="jsonl",
            max_examples=1000,  # Limit for demo
            together_config={"conversation_format": True},
        )

        job = await manager.create_fine_tuning_job(model_config, dataset_config)
        print(f"✅ Created DPO job for 70B model: {job.job_id}")

    except Exception as e:
        print(f"❌ Error: {str(e)}")


async def multi_provider_comparison():
    """Example: Compare capabilities across providers."""

    print("\n🔍 Multi-Provider Capabilities Comparison")
    print("=" * 60)

    manager = FineTuningManager()

    providers = [
        FineTuningProvider.OPENAI,
        FineTuningProvider.TOGETHER,
        FineTuningProvider.COHERE,
        FineTuningProvider.HUGGINGFACE,
        FineTuningProvider.REPLICATE,
    ]

    for provider in providers:
        capabilities = manager.get_provider_capabilities(provider)
        print(f"\n📊 {provider.value.upper()}:")

        if capabilities:
            if "supported_methods" in capabilities:
                methods = [
                    m.value if hasattr(m, "value") else str(m)
                    for m in capabilities["supported_methods"]
                ]
                print(f"   Methods: {', '.join(methods)}")

            if "supported_models" in capabilities:
                models = capabilities["supported_models"][:3]  # Show first 3
                print(f"   Models: {', '.join(models)}...")

            if "features" in capabilities:
                features = capabilities["features"][:3]  # Show first 3
                print(f"   Features: {', '.join(features)}")

            if "min_examples" in capabilities:
                print(f"   Min examples: {capabilities['min_examples']}")

            if "cost_per_token" in capabilities:
                print(f"   Cost per token: ${capabilities['cost_per_token']}")
        else:
            print("   No capabilities data available")


async def dataset_preparation_example():
    """Example: Prepare datasets from program logs."""

    print("\n📊 Dataset Preparation Example")
    print("=" * 50)

    # Simulate preparing dataset from program database
    manager = FineTuningManager()

    try:
        # This would typically point to your actual program database
        db_path = "examples/program_logs.db"
        output_path = "examples/datasets/prepared_dataset"

        print(f"📝 Preparing dataset from {db_path}...")

        dataset_info = await manager.prepare_dataset(
            program_db_path=db_path,
            output_path=output_path,
            system_prompt="You are a helpful assistant specialized in sentiment analysis.",
            max_examples=500,
            validation_split=0.2,
        )

        print("✅ Dataset prepared:")
        print(f"   Total examples: {dataset_info['total_examples']}")
        print(f"   Training examples: {dataset_info['training_examples']}")
        print(f"   Validation examples: {dataset_info['validation_examples']}")
        print(f"   Training file: {dataset_info['training_file']}")
        print(f"   Validation file: {dataset_info['validation_file']}")

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("   Note: This example requires an actual program database file")


async def job_monitoring_example():
    """Example: Monitor fine-tuning jobs across providers."""

    print("\n📈 Job Monitoring Example")
    print("=" * 50)

    # This would use actual job IDs from previous runs
    example_jobs = [
        {"job_id": "ftjob-abc123", "provider": FineTuningProvider.OPENAI},
        {"job_id": "ft-def456", "provider": FineTuningProvider.TOGETHER},
    ]

    for job_info in example_jobs:
        print(f"\n🔍 Monitoring {job_info['provider'].value} job: {job_info['job_id']}")

        try:
            manager = FineTuningManager()

            # Setup appropriate provider (would need actual API keys)
            if job_info["provider"] == FineTuningProvider.OPENAI:
                api_key = os.getenv("OPENAI_API_KEY")
                if api_key:
                    provider = OpenAIFineTuningProvider(api_key)
                    manager.register_provider(FineTuningProvider.OPENAI, provider)

                    job = await manager.get_job_status(job_info["job_id"], job_info["provider"])
                    print(f"   Status: {job.status.value}")
                    print(f"   Model: {job.model_config.base_model}")
                    if job.model_id:
                        print(f"   Fine-tuned model: {job.model_id}")
                else:
                    print("   ⚠️  OPENAI_API_KEY not set")

        except Exception as e:
            print(f"   ❌ Error: {str(e)}")


def create_sample_datasets():
    """Create sample datasets for the examples."""

    datasets_dir = Path("examples/datasets")
    datasets_dir.mkdir(parents=True, exist_ok=True)

    # Sample sentiment analysis dataset
    sentiment_data = [
        {
            "messages": [
                {"role": "system", "content": "You are a sentiment analysis assistant."},
                {"role": "user", "content": "I love this product! It's amazing."},
                {"role": "assistant", "content": "positive"},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are a sentiment analysis assistant."},
                {"role": "user", "content": "This is terrible. I hate it."},
                {"role": "assistant", "content": "negative"},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are a sentiment analysis assistant."},
                {"role": "user", "content": "It's okay, nothing special."},
                {"role": "assistant", "content": "neutral"},
            ]
        },
    ]

    # Sample conversation dataset
    conversation_data = [
        {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain quantum computing in simple terms."},
                {
                    "role": "assistant",
                    "content": "Quantum computing uses quantum mechanical phenomena like superposition and entanglement to process information in ways that classical computers cannot. Think of it as using the strange properties of atoms to solve certain problems much faster.",
                },
            ]
        },
        {
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What's the capital of France?"},
                {"role": "assistant", "content": "The capital of France is Paris."},
            ]
        },
    ]

    # Write sample datasets
    import json

    with open(datasets_dir / "sentiment_training.jsonl", "w") as f:
        for item in sentiment_data:
            f.write(json.dumps(item) + "\n")

    with open(datasets_dir / "conversation_training.jsonl", "w") as f:
        for item in conversation_data:
            f.write(json.dumps(item) + "\n")

    print("📁 Created sample datasets in examples/datasets/")


async def main():
    """Run all examples."""

    print("🌟 LLMProgram Multi-Provider Fine-tuning Examples")
    print("=" * 60)

    # Create sample datasets
    create_sample_datasets()

    # Run examples
    await openai_fine_tuning_example()
    await together_ai_fine_tuning_example()
    await multi_provider_comparison()
    await dataset_preparation_example()
    await job_monitoring_example()

    print("\n" + "=" * 60)
    print("🎉 Examples completed!")
    print("\n💡 Next steps:")
    print("   1. Set up API keys for providers you want to use")
    print("   2. Prepare your training datasets")
    print("   3. Use the CLI or Python API to start fine-tuning")
    print("   4. Monitor jobs and use fine-tuned models in your programs")


if __name__ == "__main__":
    asyncio.run(main())
