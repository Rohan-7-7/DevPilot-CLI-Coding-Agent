import { createOpenAICompatible } from "@ai-sdk/openai-compatible";
import { createOpenRouter } from "@openrouter/ai-sdk-provider";

export function getAgentModel() {
  const hasOpenRouterKey = Boolean(
    process.env.OPENROUTER_API_KEY || process.env.OPEN_ROUTER_API_KEY,
  );
  const providerName =
    process.env.AI_PROVIDER ?? (hasOpenRouterKey ? "openrouter" : "ollama");

  if (providerName === "openrouter") {
    const apiKey =
      process.env.OPENROUTER_API_KEY ?? process.env.OPEN_ROUTER_API_KEY;
    const provider = createOpenRouter({ apiKey });
    const modelId =
      process.env.OPENROUTER_DEFAULT_MODEL ?? "openrouter/free";

    return provider(modelId);
  }

  if (providerName === "ollama") {
    const provider = createOpenAICompatible({
      name: "ollama",
      baseURL: process.env.OLLAMA_BASE_URL ?? "http://localhost:11434/v1",
      apiKey: "ollama",
    });
    const modelId =
      process.env.OLLAMA_DEFAULT_MODEL ?? "qwen2.5-coder:3b";

    return provider.chatModel(modelId);
  }

  throw new Error(
    `Unsupported AI_PROVIDER "${providerName}". Use "ollama" or "openrouter".`,
  );
}
