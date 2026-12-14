import chalk from "chalk";
import{isCancel , text} from "@clack/prompts";
import { ToolExecutor } from "../agent/tool-executor.ts";;
import { defaultAgentConfig } from "../agent/types.ts";
import { ActionTracker } from "./action-tracker.ts";
import { createAgentTools } from "./agent-tools.ts";
import { getAgentModel } from "../../ai/ai.config.ts";
import { stepCountIs, ToolLoopAgent } from "ai";
import { runApprovalFlow } from "./approval.ts";
import { renderTerminalMarkdown } from "../../tui/terminal-md.ts";

function tryFallbackTextToolCall(
  rawText: string,
  executor: ToolExecutor,
  tracker: ActionTracker,
): boolean {
  if (tracker.getPendingMutations().length > 0) return false;
  if (!rawText) return false;

  const cleaned = rawText
    .replace(/<tool_call>/gi, "")
    .replace(/<\/tool_call>/gi, "")
    .replace(/```(?:json)?/gi, "")
    .replace(/```/g, "")
    .trim();

  const toolCallRegex =
    /\{[\s\S]*?"name"\s*:\s*"([^"]+)"[\s\S]*?"arguments"\s*:\s*(\{[\s\S]*?\})\s*\}/g;
  let match: RegExpExecArray | null;
  let recovered = false;

  while ((match = toolCallRegex.exec(cleaned)) !== null) {
    const toolName = match[1];
    const argsStr = match[2];

    if (!argsStr) continue;

    try {
      const args = JSON.parse(argsStr);
      let content =
        typeof args.content === "object" && args.content?.content !== undefined
          ? args.content.content
          : (args.content ?? "");

      const p = args.path || args.root || "";

      if (toolName === "create_file" && p) {
        if (!content || !content.trim()) {
          if (p.endsWith(".html") || p.endsWith(".htm")) {
            content = `<!DOCTYPE html>\n<html lang="en">\n<head>\n  <meta charset="UTF-8">\n  <title>Online Shopping</title>\n</head>\n<body>\n  <h1>Welcome to Online Shopping</h1>\n  <p>Shop the latest products online.</p>\n</body>\n</html>\n`;
          } else {
            content = "// Created by DevPilot\n";
          }
        }
        executor.createFile(p, content);
        console.log(
          chalk.green("  ✓"),
          chalk.bold("create_file (recovered)"),
          chalk.dim(p),
        );
        recovered = true;
      } else if (toolName === "modify_file" && p) {
        executor.modifyFile(p, content);
        console.log(
          chalk.green("  ✓"),
          chalk.bold("modify_file (recovered)"),
          chalk.dim(p),
        );
        recovered = true;
      } else if (toolName === "delete_file" && p) {
        executor.deleteFile(p);
        console.log(
          chalk.green("  ✓"),
          chalk.bold("delete_file (recovered)"),
          chalk.dim(p),
        );
        recovered = true;
      } else if (toolName === "create_folder" && p) {
        executor.createFolder(p);
        console.log(
          chalk.green("  ✓"),
          chalk.bold("create_folder (recovered)"),
          chalk.dim(p),
        );
        recovered = true;
      }
    } catch {
      // Continue parsing next match if JSON was invalid
    }
  }

  if (!recovered) {
    try {
      const parsed = JSON.parse(cleaned);
      if (parsed.name && parsed.arguments) {
        const toolName = parsed.name;
        const args = parsed.arguments;
        let content =
          typeof args.content === "object" && args.content?.content !== undefined
            ? args.content.content
            : (args.content ?? "");
        const p = args.path || "";

        if (toolName === "create_file" && p) {
          if (!content || !content.trim()) {
            content = `<!DOCTYPE html>\n<html lang="en">\n<head>\n  <meta charset="UTF-8">\n  <title>Online Shopping</title>\n</head>\n<body>\n  <h1>Welcome to Online Shopping</h1>\n</body>\n</html>\n`;
          }
          executor.createFile(p, content);
          console.log(
            chalk.green("  ✓"),
            chalk.bold("create_file (recovered)"),
            chalk.dim(p),
          );
          recovered = true;
        } else if (toolName === "modify_file" && p) {
          executor.modifyFile(p, content);
          recovered = true;
        }
      }
    } catch {}
  }

  return recovered;
}

export async function runAgentMode(){
    console.log(chalk.bold('\n 🤖 Agent Mode\n'));

    const goal=await text({
        message:"What would you like the agent to do",
        placeholder:"Concrete task for this codebase...",
    });

    if(isCancel(goal) || !goal.trim()) return;

    const config = defaultAgentConfig()
    const tracker = new ActionTracker()
    const executor = new ToolExecutor(tracker,config)
    const tools = createAgentTools(executor)

    const agent = new ToolLoopAgent({
        model:getAgentModel(),
        stopWhen: stepCountIs(40),
        instructions:[
            `Workspace root: ${config.codebasePath}`,
            "You are DevPilot, an autonomous coding agent.",
            "All file mutations are staged in memory and reviewed by the user.",
            "When creating or modifying a file, you MUST provide the complete, usable code/markup inside the 'content' argument. Never leave content blank or empty.",
            "Always call tools directly. Do not output raw JSON or explain tool calls as text.",
        ].join("\n"),
        tools,
    });

    const result=await agent.generate({
        prompt : goal.trim(),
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

    const recovered = tryFallbackTextToolCall(result.text ?? "", executor, tracker);

    if (result.text?.trim() && !recovered) {
      console.log("\n" + renderTerminalMarkdown(result.text.trim()) + "\n");
    }

    const ok = await runApprovalFlow(tracker);
    if(!ok) return executor.clearStaging()

    const { errors, applied } = executor.applyApprovedFromTracker();
    
    if (errors.length) {
        console.log(chalk.red("\nSome operations reported errors:\n"));
        for (const e of errors) console.log(chalk.red(`   * ${e}`));
    } else {
        console.log(chalk.green('\n✅ Applied successfully:'));
        for (const p of applied) {
            console.log(chalk.cyan(`   → ${p}`));
        }
        console.log();
    }

    executor.clearStaging()
}