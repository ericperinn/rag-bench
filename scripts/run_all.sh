#!/usr/bin/env bash
# Run the whole benchmark end to end and log to results/main/run.log.
# Every LLM response is cached, so re-running after an interruption resumes where it stopped.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/main
export PYTHONUNBUFFERED=1
# Every model is already in the local Hugging Face cache; skip the per-load Hub checks
# that get rate limited (HTTP 429) when the same models are loaded many times.
export HF_HUB_OFFLINE=1
log() { echo "[$(date '+%H:%M:%S')] $*"; }
{
  log "1/4 build testset";       uv run rag-bench build-testset --yes
  log "2/4 retrieval grid";      uv run rag-bench run-retrieval --run main
  log "3/4 generation + judge";  uv run rag-bench run-generation --run main --yes
  log "4/4 publish";             uv run rag-bench publish --run main
  log "done"
} 2>&1 | grep --line-buffered -v -i "warn\|sunset\|Loading weights" | tee -a results/main/run.log
