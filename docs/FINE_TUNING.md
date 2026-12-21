# Multi-Provider Fine-tuning Guide

The `llmprogram` package provides a unified interface for fine-tuning models across multiple providers, making it easy to create custom models tailored to your specific use cases.

## Overview

### Supported Providers

The `finetune start`, `status`, `list`, and `cancel` commands use the following
providers. Use the same `--provider` for a job throughout its lifecycle. If you
omit `--api-key`, the CLI reads the corresponding environment variable.

| Provider | `--provider` | Environment variable | Python implementation |
|----------|--------------|----------------------|-----------------------|
| OpenAI | `openai` (default) | `OPENAI_API_KEY` | `OpenAIFineTuningProvider` |
| Together.ai | `together` | `TOGETHER_API_KEY` | `TogetherAIFineTuningProvider` |

**Planned providers:** Cohere, Hugging Face, Anthropic via Bedrock, Azure OpenAI,
Google Vertex, AWS Bedrock and Replicate. These have identifiers in
`FineTuningProvider` but no built-in job implementations. For example, the
Python dataset validator can check Cohere data before job support is available.

### Fine-tuning Methods

- **SFT (Supervised Fine-Tuning)**: Standard supervised learning approach
- **DPO (Direct Preference Optimization)**: Align models with human preferences
- **RFT (Reinforcement Fine-Tuning)**: Reinforcement learning from feedback
- **LoRA (Low-Rank Adaptation)**: Parameter-efficient fine-tuning
- **QLoRA**: Quantized LoRA for memory efficiency
- **Continued Pretraining**: Continue training on domain-specific data
- **Distillation**: Transfer knowledge from larger to smaller models

## Quick Start

### 1. CLI Usage

#### Start Fine-tuning

```bash
# OpenAI GPT-4o mini with supervised fine-tuning
llmprogram finetune start myprogram.db \
  --provider openai \
  --method supervised_fine_tuning \
  --model gpt-4o-mini \
  --n-epochs 3 \
  --learning-rate 0.0001

# Together.ai Llama 3.1 with LoRA
llmprogram finetune start myprogram.db \
  --provider together \
  --method lora \
  --model meta-llama/Llama-3.1-8B \
  --n-epochs 3 \
  --api-key $TOGETHER_API_KEY

# OpenAI with DPO (Direct Preference Optimization)
llmprogram finetune start myprogram.db \
  --provider openai \
  --method direct_preference_optimization \
  --model gpt-4o-mini \
  --learning-rate 0.00005
```

#### Monitor Jobs

```bash
# Check status
llmprogram finetune status ftjob-abc123 --provider openai

# List recent jobs
llmprogram finetune list --provider together

# Cancel a job
llmprogram finetune cancel ftjob-abc123 --provider openai
```

### 2. Python API Usage

#### Basic Fine-tuning

```python
import asyncio
from llmprogram.finetuning import create_openai_fine_tuning_job, FineTuningMethod

async def main():
    # OpenAI fine-tuning
    job = await create_openai_fine_tuning_job(
        api_key="your-openai-key",
        base_model="gpt-4o-mini",
        dataset_path="training_data.jsonl",
        method=FineTuningMethod.SFT,
        epochs=3
    )
    print(f"Job created: {job.job_id}")

asyncio.run(main())
```

#### Advanced Multi-Provider Setup

```python
import asyncio
from llmprogram.finetuning import (
    FineTuningManager, OpenAIFineTuningProvider, TogetherAIFineTuningProvider,
    FineTuningProvider, FineTuningMethod, ModelConfig, DatasetConfig
)

async def advanced_example():
    # Setup manager
    manager = FineTuningManager()

    # Register providers
    openai_provider = OpenAIFineTuningProvider("your-openai-key")
    together_provider = TogetherAIFineTuningProvider("your-together-key")

    manager.register_provider(FineTuningProvider.OPENAI, openai_provider)
    manager.register_provider(FineTuningProvider.TOGETHER, together_provider)

    # Configure model and dataset
    model_config = ModelConfig(
        base_model="gpt-4o-mini",
        provider=FineTuningProvider.OPENAI,
        method=FineTuningMethod.DPO,
        learning_rate=0.0001,
        epochs=3,
        batch_size=16
    )

    dataset_config = DatasetConfig(
        file_path="training_data.jsonl",
        validation_split=0.1
    )

    # Create and monitor job
    job = await manager.create_fine_tuning_job(model_config, dataset_config)

    async for updated_job in manager.monitor_job(job.job_id, FineTuningProvider.OPENAI):
        print(f"Status: {updated_job.status.value}")
        if updated_job.status.value in ["succeeded", "failed"]:
            break

asyncio.run(advanced_example())
```

## Dataset Preparation

### From Program Logs

Automatically prepare datasets from your LLM program execution logs:

```python
from llmprogram.finetuning import FineTuningManager

async def prepare_dataset():
    manager = FineTuningManager()

    dataset_info = await manager.prepare_dataset(
        program_db_path="myprogram.db",
        output_path="training_dataset",
        system_prompt="You are a helpful assistant.",
        max_examples=1000,
        validation_split=0.1
    )

    print(f"Training examples: {dataset_info['training_examples']}")
    print(f"Training file: {dataset_info['training_file']}")
```

### Dataset Formats

#### OpenAI Chat Completion Format

```jsonl
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What is AI?"}, {"role": "assistant", "content": "AI is artificial intelligence..."}]}
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Explain quantum computing."}, {"role": "assistant", "content": "Quantum computing uses quantum mechanics..."}]}
```

#### Together.ai Format

```jsonl
{"text": "User: What is machine learning?\nAssistant: Machine learning is a subset of AI..."}
{"messages": [{"role": "user", "content": "Explain neural networks."}, {"role": "assistant", "content": "Neural networks are..."}]}
```

#### Cohere Classification Format (Python validation only)

```jsonl
{"text": "This product is amazing!", "label": "positive"}
{"text": "I hate this service.", "label": "negative"}
```

### Dataset Validation

```bash
# Validate dataset format
llmprogram validate-dataset training_data.jsonl
```

```python
# Programmatic validation
from llmprogram.finetuning import DatasetValidator, FineTuningProvider

validator = DatasetValidator()
result = await validator.validate_dataset(
    DatasetConfig(file_path="training_data.jsonl"),
    FineTuningProvider.OPENAI
)

if result["valid"]:
    print(f"Dataset valid: {result['stats']['valid_lines']} examples")
else:
    print(f"Errors: {result['errors']}")
```

## Provider-Specific Guides

### OpenAI Fine-tuning

Following OpenAI's [Model Optimization Guide](https://platform.openai.com/docs/guides/model-optimization):

```python
# Standard supervised fine-tuning
job = await create_openai_fine_tuning_job(
    api_key="sk-...",
    base_model="gpt-4o-mini",
    dataset_path="chat_data.jsonl",
    method=FineTuningMethod.SFT,
    learning_rate=0.0001,
    epochs=3
)

# Direct Preference Optimization (DPO)
model_config = ModelConfig(
    base_model="gpt-4o-mini",
    provider=FineTuningProvider.OPENAI,
    method=FineTuningMethod.DPO,
    learning_rate=0.00005,  # Lower LR for DPO
    epochs=2,
    provider_config={
        "suffix": "my-dpo-model"
    }
)

# Reinforcement Fine-Tuning (RFT)
model_config = ModelConfig(
    base_model="gpt-4o-mini",
    provider=FineTuningProvider.OPENAI,
    method=FineTuningMethod.RFT,
    provider_config={
        "grader_config": {
            "type": "model_based",
            "model": "gpt-4"
        }
    }
)
```

**Features:**
- Epoch-based checkpoints for recovery
- Vision fine-tuning for GPT-4o
- Structured output fine-tuning
- Built-in validation and metrics

### Together.ai Fine-tuning

Following Together.ai's [Fine-tuning Quickstart](https://docs.together.ai/docs/fine-tuning-quickstart):

```python
# LoRA fine-tuning
job = await create_together_fine_tuning_job(
    api_key="your-key",
    base_model="meta-llama/Llama-3.1-8B",
    dataset_path="conversation_data.jsonl",
    method=FineTuningMethod.LORA,
    lora_rank=16,
    learning_rate=0.0001
)

# Long-context fine-tuning
model_config = ModelConfig(
    base_model="meta-llama/Llama-3.1-70B",
    provider=FineTuningProvider.TOGETHER,
    method=FineTuningMethod.LORA,
    provider_config={
        "max_sequence_length": 32768,  # 32K context
        "lora_config": {
            "rank": 8,
            "alpha": 16,
            "dropout": 0.1
        }
    }
)

# DPO training
model_config = ModelConfig(
    base_model="meta-llama/Llama-3.1-8B",
    provider=FineTuningProvider.TOGETHER,
    method=FineTuningMethod.DPO,
    learning_rate=0.00005,
    provider_config={
        "training_type": "dpo",
        "beta": 0.1  # DPO beta parameter
    }
)
```

**Features:**
- Long-context training (up to 32K tokens)
- LoRA and full fine-tuning
- Support for conversation datasets
- Multiple Llama model variants

## Best Practices

### Dataset Quality

1. **Size Requirements:**
   - OpenAI: 10+ examples (50-100 recommended)
   - Together.ai: 5+ examples
   - Quality over quantity: Better to have 100 high-quality examples than 1000 poor ones

2. **Data Format:**
   - Consistent formatting across examples
   - Clear system prompts
   - Diverse but relevant examples
   - Proper validation splits (10-20%)

3. **Content Guidelines:**
   - Representative of your use case
   - Balanced across different scenarios
   - Free of personally identifiable information
   - Consistent style and tone

### Hyperparameter Tuning

1. **Learning Rate:**
   - OpenAI: 0.00001 - 0.001 (multiplier format)
   - Together.ai: 0.00001 - 0.0001
   - Start conservative, increase if underfitting

2. **Epochs:**
   - Start with 1-3 epochs
   - Monitor for overfitting
   - Use validation metrics to guide

3. **Batch Size:**
   - Larger batches for stable training
   - Smaller batches for memory constraints
   - Typical range: 4-32

### Cost Optimization

1. **Provider Selection:**
   - OpenAI: Higher quality, higher cost
   - Together.ai: Good balance of quality and cost

2. **Model Size:**
   - Start with smaller models (8B vs 70B)
   - Use LoRA instead of full fine-tuning when possible
   - Consider distillation for deployment

3. **Dataset Size:**
   - Start small and iterate
   - Use validation sets to avoid overfitting
   - Quality over quantity

### Monitoring and Evaluation

1. **Track Metrics:**
   ```python
   # Monitor job progress
   async for job in manager.monitor_job(job_id, provider):
       print(f"Status: {job.status.value}")
       if job.metrics:
           print(f"Metrics: {job.metrics}")
   ```

2. **Validation:**
   - Hold out test sets for evaluation
   - Compare against base model performance
   - Test on real-world scenarios

3. **Model Management:**
   ```python
   # List all fine-tuned models
   jobs = await manager.list_jobs(FineTuningProvider.OPENAI)
   for job in jobs:
       if job.status.value == "succeeded":
           print(f"Model: {job.model_id}")
   ```

## Troubleshooting

### Common Issues

1. **Dataset Validation Errors:**
   ```bash
   # Check dataset format
   llmprogram validate-dataset your_data.jsonl
   ```

2. **API Key Issues:**
   ```bash
   # Set environment variables
   export OPENAI_API_KEY="sk-..."
   export TOGETHER_API_KEY="your-key"

   # Or pass directly
   llmprogram finetune start data.db --api-key your-key
   ```

3. **Job Failures:**
   - Check dataset format and size
   - Verify hyperparameters are in valid ranges
   - Monitor system prompts for consistency
   - Check for data quality issues

### Error Messages

| Error | Solution |
|-------|----------|
| "Dataset validation failed" | Check format, fix JSON errors, ensure minimum examples |
| "Insufficient examples" | Add more training data or reduce validation split |
| "API key required" | Set environment variable or pass --api-key |
| "Model not supported" | Check provider capabilities, use supported model |
| "Rate limit exceeded" | Wait and retry, or contact provider for limits |

### Getting Help

1. **Check Logs:**
   ```python
   import logging
   logging.basicConfig(level=logging.DEBUG)
   ```

2. **Provider Documentation:**
   - [OpenAI Fine-tuning](https://platform.openai.com/docs/guides/fine-tuning)
   - [Together.ai Fine-tuning](https://docs.together.ai/docs/fine-tuning-quickstart)

3. **Community Support:**
   - GitHub Issues: Report bugs and feature requests
   - Discussions: Ask questions and share experiences

## Advanced Topics

### Custom Providers

To add a provider in Python, implement `create_job`, `get_job_status`,
`cancel_job` and `list_jobs` on a subclass of `BaseFineTuningProvider`.
Register the instance with `FineTuningManager.register_provider` using its
`FineTuningProvider` identifier. Registration applies only to that manager.
It does not add a new `--provider` choice to the CLI.

### Batch Processing

Fine-tune multiple models with different configurations:

```python
configs = [
    {"provider": "openai", "method": "supervised_fine_tuning", "epochs": 1},
    {"provider": "openai", "method": "supervised_fine_tuning", "epochs": 3},
    {"provider": "together", "method": "lora", "lora_rank": 8},
    {"provider": "together", "method": "lora", "lora_rank": 16},
]

jobs = []
for config in configs:
    job = await create_fine_tuning_job(config)
    jobs.append(job)

# Monitor all jobs
for job in jobs:
    final_job = await wait_for_completion(job)
    print(f"Config {config}: {final_job.status}")
```

### Integration with LLM Programs

Use fine-tuned models in your LLM programs:

```yaml
# program.yaml
name: custom_sentiment_analysis
model:
  provider: openai
  name: ft:gpt-4o-mini:my-org:sentiment:abc123  # Your fine-tuned model
  temperature: 0.3

system_prompt: |
  You are a sentiment analysis assistant fine-tuned for customer reviews.

template: |
  Analyze the sentiment of this text: {{text}}
```

```python
# Use in Python
from llmprogram import LLMProgram

async with LLMProgram("program.yaml") as program:
    result = await program(text="This product is amazing!")
    print(result)  # Uses your fine-tuned model
```

## Examples

See `examples/fine_tuning_example.py` for complete working examples demonstrating:

- OpenAI fine-tuning with different methods
- Together.ai LoRA and DPO training
- Multi-provider capability comparison
- Dataset preparation from program logs
- Job monitoring and management

Run the examples:

```bash
cd examples
python fine_tuning_example.py
```

## Conclusion

The multi-provider fine-tuning system in `llmprogram` makes it easy to:

- **Experiment** with different providers and methods
- **Optimize** for cost, quality, and speed
- **Scale** from prototypes to production
- **Integrate** fine-tuned models seamlessly

Start with the CLI for quick experiments, then use the Python API for production workflows. The unified interface means you can easily switch providers or compare results without changing your code structure.

For the latest supported providers, run `llmprogram finetune start --help`.
