import { tool } from "ai";
import {z} from "zod";
import type { ToolExecutor } from "./tool-executor";

const agentToolSchemas = {
  read_file: z.object({
    path: z.string().describe("Relative file path"),
  }),
  create_file: z.object({
    path: z.string().describe("Relative file path to create"),
    content: z
      .string()
      .describe(
        "Complete content of the new file. Must include full code or markup, never leave empty.",
      ),
  }),
  modify_file: z.object({
    path: z.string(),
    content: z.string().describe("Complete new file contents"),
  }),
  delete_file: z.object({ path: z.string() }),
  create_folder: z.object({
    path: z.string().describe("Relative directory path"),
  }),
  list_files: z.object({
    path: z.string(),
    recursive: z.boolean().optional().default(false),
  }),
  search_files: z.object({
    root: z.string().describe("Directory to search, relative to root"),
    pattern: z.string().describe("Glob-like pattern using * and ** (forward slashes)"),
    content_contains: z.string().optional(),
  }),
  analyze_codebase: z.object({ path: z.string().default(".") }),
  execute_shell: z.object({
    command: z.string().describe("Single command; runs with shell: true"),
  }),
  list_skills: z.object({}),
  read_skill: z.object({ path: z.string() }),
};

export function createAgentTools(executor: ToolExecutor) {
    return{
        read_file: tool({
      description:
        "Read a text file from the workspace. Use a path relative to the project root.",
      inputSchema: agentToolSchemas.read_file,
      execute: async ({ path: p }) => executor.readFile(p),
    }),

    create_file: tool({
      description:
        "Stage creation of a new file (not written until the user approves).",
      inputSchema: agentToolSchemas.create_file,
      execute: async ({ path: p, content }) => executor.createFile(p, content),
    }),

    modify_file: tool({
      description:
        "Stage a full-file replacement for an existing file (pending approval).",
      inputSchema: agentToolSchemas.modify_file,
      execute: async ({ path: p, content }) => executor.modifyFile(p, content),
    }),

    delete_file: tool({
      description: "Stage deletion of a file (pending approval).",
      inputSchema: agentToolSchemas.delete_file,
      execute: async ({ path: p }) => executor.deleteFile(p),
    }),

    create_folder: tool({
      description:
        "Stage creation of a directory tree (pending approval). Uses mkdir -p on apply.",
      inputSchema: agentToolSchemas.create_folder,
      execute: async ({ path: p }) => executor.createFolder(p),
    }),

    list_files: tool({
      description: "List files and directories under a path.",
      inputSchema: agentToolSchemas.list_files,
      execute: async ({ path: p, recursive }) =>
        executor.listFiles(p, recursive),
    }),

    search_files: tool({
      description:
        'Find files matching a glob pattern (e.g. "*.ts", "**/*.md"). Optional content substring filter.',
      inputSchema: agentToolSchemas.search_files,
      execute: async ({ root, pattern, content_contains }) =>
        executor.searchFiles(root, pattern, content_contains),
    }),

    analyze_codebase: tool({
      description:
        "Summarize structure: file counts, size, extensions. Read-only.",
      inputSchema: agentToolSchemas.analyze_codebase,
      execute: async ({ path: p }) => executor.analyzeCodebase(p),
    }),

    execute_shell: tool({
      description:
        "Queue a shell command to run in the workspace after user approval. Use with care.",
      inputSchema: agentToolSchemas.execute_shell,
      execute: async ({ command }) => executor.queueShell(command),
    }),

    list_skills: tool({
      description:
        "List absolute paths to SKILL.md files under configured skill directories (Cursor / Claude).",
      inputSchema: agentToolSchemas.list_skills,
      execute: async () => executor.listSkills(),
    }),

    read_skill: tool({
      description:
        "Read a SKILL.md file. Path must be absolute and under skill roots, or use a path returned by list_skills.",
      inputSchema: agentToolSchemas.read_skill,
      execute: async ({ path: p }) => executor.readSkill(p),
    }),
    }
}