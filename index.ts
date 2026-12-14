#!/usr/bin/env bun

import {Command} from "commander";
import { runWakeup } from "./tui/wakeup";

const program = new Command();

program
  .name("DevPilot-build")
  .description("DevPilot cli")
  .version("0.0.1")

program
  .command("wakeup")
  .description("Show the banner and start CLI mode")
  .action(
    async()=>{
        await runWakeup();
    }
)

await program.parseAsync(process.argv);

