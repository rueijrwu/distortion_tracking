# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Project rules (coordinator workflow)

## Roles
- The main Claude session is the **coordinator** and only coordinates: it delegates, tracks status and reports. It does not plan, implement or audit itself.
- **Planner and auditor:** use advisor tools.
- **Implementation:** gpt-6.2-sol, xhigh effort. All implementation must follow the current plan.
- **Audit:** every implementation must be audited by the auditor (advisor tools) before it is accepted.
- **Mechanical work** (reads, runs, checks): gpt-6-luna, low effort.
- **Sandbox failure fallback:** if a task fails because of the sandbox, use Haiku 5.5 (build/run only).
- Use Fable 5.2 only when the user explicitly asks for it in that message.

## Codex commands for subagents
- Dispatch every Codex role with `/codex:rescue --background` (the `codex:codex-rescue` agent with `run_in_background`); never wait or poll in the foreground.
- Planner / auditor: use advisor tools.
- Implementation (edit only, no execution): `/codex:rescue --background --write --model gpt-6.2-sol --effort xhigh <task>`. Sol never runs Python or tests. `--effort max` is rejected.
- Mechanical work (reads, runs, checks): `/codex:rescue --background --model gpt-6-luna --effort low <task>`; add `--write` when files are written.
- Use `--fresh` for a new task; `--resume` only to continue the same task.
- Order: plan -> implement -> audit before running -> run -> audit results.
- Reviews: run `/codex:review --background` and report only when the completion notification arrives.
- Monitor every dispatched subagent: heartbeat every 5 min, watch the job log (not the agent .output file), and log status to `runs\subagent_status.log`.

## Reporting
- Write reports to the user in ASD-STE100 Simplified Technical English (about 80%): short sentences, one idea each, active voice, simple words, numbered steps for procedures.

## Model terms
- Add model terms one at a time. After each rung, show the user its results. Do not add or run the next term without the user's explicit permission.

## Plans
- Do not create temporary or separate plan files. All plans must be consolidated into and updated in `CURRENT_PLAN.md`.

## Scripts and outputs
- Every script in `Script\` writes its output only to one folder in `runs\` with a shorter, meaningful name matching the script.
- `Script\` holds only scripts. Smoke tests, probes and logs go to `runs\`, never the project root or system temp.
- Documents must have no path dependency on the `runs\` folder.
- Most experiment/script results can be written to `Record.md` as record/documentation.

## Python
- Invoke `C:\Users\rueijrwu\.pyenv-win-venv\envs\venv\Scripts\python.exe` by absolute path.

## Project facts
- Project-specific content (goals, results, script map, gotchas) goes in `Manifest.md`, never in this file. Read it before project work.
