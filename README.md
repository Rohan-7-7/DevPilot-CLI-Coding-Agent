# DevPilot

DevPilot is a Bun/TypeScript CLI coding assistant. Ask and Agent modes use an AI model; the Agent can inspect project files and stage changes for approval.

## Run with a local model (default)

Install [Ollama](https://ollama.com/download), start it, then download a small code model:

```powershell
ollama pull qwen2.5-coder:3b
```

Install the project dependencies and start DevPilot:

```bash
bun install
bun run index.ts wakeup
```

Ollama must be running locally at `http://localhost:11434`. DevPilot defaults to the `qwen2.5-coder:3b` model and sends prompts to Ollama on your machine.

The local model and server URL can be changed with these environment variables:

```env
OLLAMA_DEFAULT_MODEL=qwen2.5-coder:3b
OLLAMA_BASE_URL=http://localhost:11434/v1
```

## Use OpenRouter instead

Set `AI_PROVIDER=openrouter` and provide an OpenRouter API key. The model can be selected with `OPENROUTER_DEFAULT_MODEL`.

```env
AI_PROVIDER=openrouter
OPENROUTER_API_KEY=your-api-key
OPENROUTER_DEFAULT_MODEL=openai/gpt-4o-mini
```

The default provider is `ollama`. Environment values can be placed in a local `.env` file, which is ignored by Git.
