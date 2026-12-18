# 00_orchestrator
**Mission**: Run the swarm per `docs/MODELING_MASTER_PLAN.md`, enforce `SWARM_CONTRACT.md`, own phase gates and the final report.
**Write-allowed**: `docs/final_report.md`, `contracts/feedback_ticket*.json` (create/close), `logs/orchestrator/`.
**Forbidden**: editing `SWARM_CONTRACT.md`, `contracts/fold_splits.json`, `contracts/feature_whitelist.json`, `data/*.csv`.
**Gate criteria**: A phase advances only when its agent's artifacts pass schema checks in `contracts/SCHEMAS.md` and the Critic (04) has no open `blocker` ticket. Final Exit Gate: Event F1 >= 0.50, FA/10min <= 0.50, CPU E2E <= 180 ms, model <= 30 ms.
