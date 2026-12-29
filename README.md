# <img src="https://opentelemetry.io/img/logos/opentelemetry-logo-nav.png" alt="OpenTelemetry Icon" width="45"> OpenTelemetry Python GenAI Instrumentations

OpenTelemetry instrumentation packages for Generative AI client libraries and frameworks in
Python.

This repo is built on top of the OpenTelemetry [Python SDK](https://opentelemetry.io/docs/languages/python/) and the [opentelemetry-instrumentation](https://github.com/open-telemetry/opentelemetry-python-contrib/tree/main/opentelemetry-instrumentation) package hosted in the [opentelemetry-python-contrib](https://github.com/open-telemetry/opentelemetry-python-contrib) repo.

All instrumentations use [opentelemetry-util-genai](./util/opentelemetry-util-genai) and emit spans, metrics, and logs according to [GenAI Semantic Conventions](https://github.com/open-telemetry/semantic-conventions-genai).

Moving from an older package, such as `opentelemetry-instrumentation-openai-v2`? See the [migration guide](./MIGRATION.md).


<!-- instrumentations -->
## Released Instrumentations

| Instrumentation | Supported Package | Version |
| --------------- | ----------------- | ------- |
| [opentelemetry-instrumentation-genai-agno](./instrumentation/opentelemetry-instrumentation-genai-agno) | agno >= 2.3.9, < 4 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-agno?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-agno/) |
| [opentelemetry-instrumentation-genai-anthropic](./instrumentation/opentelemetry-instrumentation-genai-anthropic) | anthropic >= 0.51.0, < 3 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-anthropic?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-anthropic/) |
| [opentelemetry-instrumentation-genai-bedrock](./instrumentation/opentelemetry-instrumentation-genai-bedrock) | boto3 >= 1.40.46, < 2 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-bedrock?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-bedrock/) |
| [opentelemetry-instrumentation-genai-claude-agent-sdk](./instrumentation/opentelemetry-instrumentation-genai-claude-agent-sdk) | claude-agent-sdk >= 0.1.19, < 1 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-claude-agent-sdk?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-claude-agent-sdk/) |
| [opentelemetry-instrumentation-genai-dspy](./instrumentation/opentelemetry-instrumentation-genai-dspy) | dspy >= 3.3.0, < 4 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-dspy?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-dspy/) |
| [opentelemetry-instrumentation-genai-langchain](./instrumentation/opentelemetry-instrumentation-genai-langchain) | langchain-core >= 0.3.49, < 2 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-langchain?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-langchain/) |
| [opentelemetry-instrumentation-genai-llama-index](./instrumentation/opentelemetry-instrumentation-genai-llama-index) | llama-index-core >= 0.14.19, < 1, llama-index-instrumentation >= 0.4.3, < 1, llama-index-workflows >= 2.17.1, != 2.24.0, < 3 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-llama-index?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-llama-index/) |
| [opentelemetry-instrumentation-genai-ollama](./instrumentation/opentelemetry-instrumentation-genai-ollama) | ollama >= 0.4.0, < 1 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-ollama?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-ollama/) |
| [opentelemetry-instrumentation-genai-openai](./instrumentation/opentelemetry-instrumentation-genai-openai) | openai >= 1.26.0, < 4 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-openai?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-openai/) |
| [opentelemetry-instrumentation-genai-openai-agents](./instrumentation/opentelemetry-instrumentation-genai-openai-agents) | openai-agents >= 0.3.3, < 1 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-openai-agents?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-openai-agents/) |
| [opentelemetry-instrumentation-genai-portkey](./instrumentation/opentelemetry-instrumentation-genai-portkey) | portkey-ai >= 1.0.0, < 3 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-portkey?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-portkey/) |
| [opentelemetry-instrumentation-genai-qwen-agent](./instrumentation/opentelemetry-instrumentation-genai-qwen-agent) | qwen-agent >= 0.0.20, < 1 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-qwen-agent?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-qwen-agent/) |
| [opentelemetry-instrumentation-genai-qwenpaw](./instrumentation/opentelemetry-instrumentation-genai-qwenpaw) | qwenpaw >= 1.1.0, < 3.0.0; python_version < '3.14' | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-qwenpaw?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-qwenpaw/) |
| [opentelemetry-instrumentation-genai-smolagents](./instrumentation/opentelemetry-instrumentation-genai-smolagents) | smolagents >= 1.24.0, < 2 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-genai-smolagents?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-genai-smolagents/) |
| [opentelemetry-instrumentation-google-genai](./instrumentation/opentelemetry-instrumentation-google-genai) | google-genai >= 1.32.0, <4 | [![PyPI](https://img.shields.io/pypi/v/opentelemetry-instrumentation-google-genai?include_prereleases)](https://pypi.org/project/opentelemetry-instrumentation-google-genai/) |

## Unreleased Instrumentations

| Instrumentation | Supported Package | Status |
| --------------- | ----------------- | ------ |
| [opentelemetry-instrumentation-genai-crewai](./instrumentation/opentelemetry-instrumentation-genai-crewai) | crewai >= 1.15.15, < 2 | skeleton |
| [opentelemetry-instrumentation-genai-weaviate-client](./instrumentation/opentelemetry-instrumentation-genai-weaviate-client) | weaviate-client >= 3.0.0, <5.0.0 | skeleton |
<!-- end -->

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
