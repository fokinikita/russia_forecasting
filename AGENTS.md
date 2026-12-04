# Agent instructions: russia_forecasting

These are standing instructions for the coding agent, based on the owner's server-first workflow and the inspected setup on 2026-12-04. Verify live configuration before changing it.

## Standing working agreement

- The owner wants execution, tests, jobs, training and runtime verification on the Linux server `flip` by default. Windows/Desktop is for review, editing and selective synchronization. Local success alone is not server validation.
- Routine task-related implementation, focused restarts/deployments, commits and normal pushes are authorized. Do the work without asking for repeated confirmation. Still honor tool permission boundaries and ask when genuinely missing information or a destructive/out-of-scope action requires it.
- At the start, read the shared `AGENTS.md` in `/root/projects` on the server or the Desktop parent on Windows, this file, and any deeper instructions. New explicit user instructions take precedence. Existing `CLAUDE.md` files contain useful project constraints; preserve their domain/data protections.
- Check repository identity, branch, HEAD, upstream, worktree/staged/untracked state and the active deployment before editing. Preserve existing work. Prefer an isolated server worktree/container for validation when source is mounted into running services.
- Use `ssh flip-codex` for Docker inspection (`sudo -n /snap/bin/docker ...`). Its sudo grant covers Docker only; `/root/projects` and systemd administration normally require the already-configured `ssh flip` administrator connection. Do not broaden permissions or use privileged container mounts to bypass this separation.
- Verify the changed behavior on the server with relevant tests and a focused runtime check. Inspect service/job outcomes and recent redacted logs. Use isolated data and no-notify/dry-run modes where they actually suppress side effects. Documentation-only changes need server file validation, not a production restart.
- Commit only task-owned paths/hunks, with no secrets or runtime data. Fetch before pushing; preserve branch intent and use normal non-force pushes. Do not reset, clean, auto-stash, overwrite dirty files, or stage unrelated work. If the branch diverges, use an isolated checkout and resolve deliberately.
- Keep Desktop checkouts current when requested or after a useful completed deployment: fetch, compare branches/changes, and fast-forward only a clean matching checkout. Preserve feature branches and non-Git copies; use a separate worktree/copy if necessary. Synchronize versioned source/instructions, not `.env`, credentials, production databases or large runtime artifacts.
- Finish by stating server checks and their results, deployment status, commit/push status, and which local copies were updated. Update these instructions when topology or workflow changes; re-check current state rather than treating setup-time observations as permanent.

## Project and locations

Download macroeconomic series, compare forecasting models, publish forecasts and dashboards.

- Server: `/root/projects/russia_forecasting`
- Desktop: `C:/Users/pc/Dropbox/ПК/Desktop/russia_forecasting`
- Inspected server/primary branch: `autopipeline_v2`. This is a reference, not permission to switch branches automatically.

## Runtime and schedules

Compose airflow, container russia-forecasting-airflow. This has its own Airflow/Python/R environment, metadata, data and results volumes. Host port 8095 maps to container 8080 and is covered by the existing firewall rules.

Its own Airflow DAG russia_forecasting_weekly from orchestration/dags/russia_forecasting.py. Do not confuse it with the host /root/airflow scheduler managing the property projects.

## Relationships and persistent data

Python/R model dependencies are built into the image; input/output data are persistent volumes. The project is operationally separate from the property scraper pipeline despite sharing the host.

## Validation and deployment

Run appropriate tests/test_service.py and tests/test_mfbvar.py in the matching server image/environment. Check scheduler heartbeat, latest weekly DAG outcome, output timestamps and dashboard response; container health alone is not model-pipeline verification.

For Compose work, inspect `docker compose config --quiet`, the relevant service names and actual mounts. If only mounted Python source changed, restart only the affected long-running service when required; new scheduled job containers pick up the checkout. If dependencies or copied source changed, rebuild the affected image before recreating that service. Environment changes require recreation; a plain restart does not reload Compose environment settings. For systemd work, inspect the installed unit, restart the affected service after validation, and use daemon-reload only if its unit changed. Preserve networks, volumes and existing scheduled work.

## Project-specific constraints

- Keep the deployed autopipeline_v2 branch; README references to other branches may be historical.
- Preserve the persistent volumes, forecast history, backtest splits and resource limits. Full backtests/training can take hours; use a bounded relevant check when possible.
- Code is built into the image; inspect build inputs before deployment. Do not replace the property-project Airflow environment or install R/Python packages into it.
