import chalk from "chalk";
import { confirm, isCancel, text } from "@clack/prompts";
import { ToolLoopAgent, stepCountIs, tool } from "ai";
import { z } from "zod";
import { getAgentModel } from "../../ai/ai.config.ts";
import { ActionTracker } from "../agent/action-tracker.ts";
import { ToolExecutor } from "../agent/tool-executor.ts";
import { defaultAgentConfig } from "../agent/types.ts";
import { renderTerminalMarkdown } from "../../tui/terminal-md.ts";
import { runApprovalFlow } from "../agent/approval.ts";
// import { createWebTools } from "../plan/web-tools.ts";

const askToolSchemas = {
  read_file: z.object({ path: z.string().describe("Relative file path") }),
  list_files: z.object({
    path: z.string(),
    recursive: z.boolean().optional().default(false),
  }),
  search_files: z.object({
    root: z.string(),
    pattern: z.string(),
    content_contains: z.string().optional(),
  }),
  analyze_codebase: z.object({ path: z.string().default(".") }),
  list_skills: z.object({}),
  read_skill: z.object({ path: z.string() }),
};

function createAskTools(executor: ToolExecutor) {
  return {
    read_file: tool({
      description:
        "Read a text file from the workspace. Use a path relative to the project root.",
      inputSchema: askToolSchemas.read_file,
      execute: async ({ path: p }) => executor.readFile(p),
    }),

    list_files: tool({
      description: "List files and directories under a path.",
      inputSchema: askToolSchemas.list_files,
      execute: async ({ path: p, recursive }) =>
        executor.listFiles(p, recursive),
    }),

    search_files: tool({
      description:
        'Find files matching a glob pattern (e.g. "*.ts", "**/*.md"). Optional content substring filter.',
      inputSchema: askToolSchemas.search_files,
      execute: async ({ root, pattern, content_contains }) =>
        executor.searchFiles(root, pattern, content_contains),
    }),

    analyze_codebase: tool({
      description:
        "Summarize structure: file counts, size, extensions. Read-only.",
      inputSchema: askToolSchemas.analyze_codebase,
      execute: async ({ path: p }) => executor.analyzeCodebase(p),
    }),

    list_skills: tool({
      description:
        "List absolute paths to SKILL.md files under configured skill directories (Cursor / Claude).",
      inputSchema: askToolSchemas.list_skills,
      execute: async () => executor.listSkills(),
    }),

    read_skill: tool({
      description:
        "Read a SKILL.md file. Path must be absolute and under skill roots, or use a path returned by list_skills.",
      inputSchema: askToolSchemas.read_skill,
      execute: async ({ path: p }) => executor.readSkill(p),
    }),
  };
}

function asMd(question: string, answer: string): string {
  return `# Ask Mode\n\n## Question\n\n${question.trim()}\n\n## Answer\n\n${answer.trim()}\n`;
}

export async function runAskMode() {
  console.log(chalk.bold("\n❓ Ask Mode\n"));

  const question = await text({ message: "What do you want to ask?" });
  if (isCancel(question) || !question.trim()) return;

  const config = defaultAgentConfig();
  config.tools.allowFileCreation = true;
  config.tools.allowFileModification = false;
  config.tools.allowFolderCreation = false;
  config.tools.allowShellExecution = false;

  const tracker = new ActionTracker();
  const executor = new ToolExecutor(tracker, config);


  const tools = {
    ...createAskTools(executor),
    // ...createWebTools(tracker)
  };

  const model = getAgentModel();
  const agent = new ToolLoopAgent({
    model,
    stopWhen: stepCountIs(20),
    instructions: [
      "You are DevPilot Ask Mode. You converse with the user and answer questions about the current workspace.",
      "For greetings, casual chat, or general programming questions, respond directly in natural language without using any tools.",
      "Only use read-only workspace tools when the user specifically asks about files, code, or project structure.",
      "Never output raw JSON or code blocks representing tool calls as regular chat text. Use the provided tools directly.",
    ].join("\n"),
    tools,
  });

  const result = await agent.generate({
    prompt: question.trim(),
    onStepFinish: ({ toolCalls }) => {
      for (const tc of toolCalls) {
        const preview = JSON.stringify(tc.input).slice(0, 160);
        console.log(
          chalk.green("  ✓"),
          chalk.bold(String(tc.toolName)),
          chalk.dim(preview + (preview.length >= 160 ? "..." : "")),
        );
      }
    },
  });
  const answer = result.text?.trim() || "(no answer)";

  console.log("\n" + renderTerminalMarkdown(answer) + "\n");

  const wantsSave = await confirm({
    message:"Save this answer to a .md file in the current directory?",
    initialValue:false,
  });
  if (isCancel(wantsSave) || !wantsSave) return;

  const filename = await text({
    message:"Filename",
    initialValue:"ask.md",
     validate: (v) => {
      const s = (v ?? '').trim();
      if (!s) return 'Required';
      if (s.includes('..') || s.includes('/') || s.includes('\\')) return 'No paths';
      if (!s.toLowerCase().endsWith('.md')) return 'Must end with .md';
    },
  })

  if(isCancel(filename)) return;

  executor.createFile(filename , asMd(question , answer));
  const ok = await runApprovalFlow(tracker);
  if(!ok) return executor.clearStaging();

  executor.applyApprovedFromTracker();
  executor.clearStaging();
}
