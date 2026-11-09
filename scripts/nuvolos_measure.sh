#!/usr/bin/env bash
# Runs the whole measurement suite of the bot on a Nuvolos GPU application, unattended.
#
# Usage, from a clone of the repository:
#   nohup bash scripts/nuvolos_measure.sh > /dev/null 2>&1 &
#   tail -f "$(cat /files/eval3-results/latest.txt)/run.log"
#
# Every step writes into one results folder (default /files/eval3-results/<date-time>/,
# which the Nuvolos file browser shows), with the full output in run.log and a table
# of the steps in summary.md. A failing step is recorded and the run goes on. The path
# of the newest folder is written to latest.txt: /files does not accept symbolic links.
#
# Settings (environment variables):
#   MODELS          comma-separated presets to compare (default: the configured model)
#   KEEP_MODELS=1   keep the weights of the compared models (default: delete all but the default)
#   WORDING_SAMPLE  benchmark questions for the wording measurement (default 100)
#   RESULTS_ROOT    parent folder of the results (default /files/eval3-results)
#   PYTHON          interpreter (default /opt/conda/bin/python, the base environment)
#   HF_HOME         Hugging Face cache (default ~/hf-cache)
#   ALLOW_CPU=1     run without a GPU (for a dry run on another machine)

set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

if [ -z "${PYTHON:-}" ]; then
    if [ -x /opt/conda/bin/python ]; then PYTHON=/opt/conda/bin/python; else PYTHON=python3; fi
fi
export HF_HOME="${HF_HOME:-$HOME/hf-cache}"
# pip may only install what is missing, never update itself or keep downloads: the
# home folder has a quota, and the pip cache alone used 3 GB of it.
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_CACHE_DIR=1

RESULTS_ROOT="${RESULTS_ROOT:-/files/eval3-results}"
RUN_DIR="$RESULTS_ROOT/$(date +%Y%m%d-%H%M)"
mkdir -p "$RUN_DIR" || exit 1
echo "$RUN_DIR" > "$RESULTS_ROOT/latest.txt"
LOG="$RUN_DIR/run.log"
exec > >(tee -a "$LOG") 2>&1

STEP_NAMES=()
STEP_RESULTS=()
STEP_SECONDS=()

# Runs a step, prints its output and records whether it passed and how long it took.
run_step() {
    local name="$1"
    shift
    local started status
    echo
    echo "=== $name ($(date +%H:%M:%S))"
    started=$(date +%s)
    "$@"
    status=$?
    STEP_NAMES+=("$name")
    STEP_SECONDS+=("$(($(date +%s) - started))")
    if [ "$status" -eq 0 ]; then STEP_RESULTS+=("ok"); else STEP_RESULTS+=("failed ($status)"); fi
    echo "=== $name: ${STEP_RESULTS[${#STEP_RESULTS[@]} - 1]} in ${STEP_SECONDS[${#STEP_SECONDS[@]} - 1]}s"
    return 0
}

write_summary() {
    local summary="$RUN_DIR/summary.md" i
    {
        echo "# Measurement run $(basename "$RUN_DIR")"
        echo
        echo "Commit: $(git rev-parse --short HEAD 2>/dev/null) on $(git branch --show-current 2>/dev/null)"
        echo
        echo "| Step | Result | Duration |"
        echo "|---|---|---|"
        for i in "${!STEP_NAMES[@]}"; do
            echo "| ${STEP_NAMES[$i]} | ${STEP_RESULTS[$i]} | ${STEP_SECONDS[$i]}s |"
        done
    } > "$summary"
    echo
    cat "$summary"
}

machine_info() {
    nvidia-smi
    free -h
    echo "CPU cores: $(nproc)"
    df -h ~ /files
    du -sh ~/.cache/* "$HF_HOME"/* 2>/dev/null
    "$PYTHON" --version
}

install_requirements() {
    if "$PYTHON" -c "import torch, transformers" 2>/dev/null; then
        echo "torch and transformers are installed."
    else
        "$PYTHON" -m pip install --no-cache-dir -r requirements.txt || return 1
    fi
    "$PYTHON" -c "import pytest" 2>/dev/null \
        || "$PYTHON" -m pip install --no-cache-dir -r requirements-dev.txt
}

check_gpu() {
    "$PYTHON" -c "
import torch, transformers
print('torch', torch.__version__, 'transformers', transformers.__version__)
print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
raise SystemExit(0 if torch.cuda.is_available() else 1)
"
}

# Hugging Face id of a preset, to find and delete its weights.
model_id() {
    "$PYTHON" -c "from atai_agent.llm import resolve_model; print(resolve_model('$1').model_id)"
}

# Free space, in GB, of the file system that holds the Hugging Face cache. The quota of
# the home folder can be smaller, so a download may still fail; the step then fails.
free_gb() {
    mkdir -p "$HF_HOME"
    df -Pk "$HF_HOME" | awk 'NR == 2 { print int($4 / 1048576) }'
}

delete_weights() {
    local id
    id=$(model_id "$1") || return 1
    echo "Deleting the cached weights of $id"
    if command -v hf > /dev/null && hf cache rm "model/$id" -y; then
        return 0
    fi
    rm -rf "$HF_HOME/hub/models--${id//\//--}"
}

compare_model() {
    local model="$1"
    echo "Free space for the Hugging Face cache: $(free_gb) GB"
    "$PYTHON" scripts/compare_models.py --models "$model" --markdown "$RUN_DIR/model-$model.md"
}

measure_wording() {
    "$PYTHON" scripts/evaluate_wording.py --sample "${WORDING_SAMPLE:-100}" > "$RUN_DIR/wording.md"
}

measure_latency() {
    "$PYTHON" scripts/llm_latency.py --graph --runs 10 | tee "$RUN_DIR/latency.txt"
}

disk_use() {
    du -sh ~/.cache/* "$HF_HOME"/* 2>/dev/null
    df -h ~
}

echo "Results: $RUN_DIR"
echo "Python: $PYTHON, HF_HOME: $HF_HOME"
run_step "Machine information" machine_info
run_step "Requirements" install_requirements
run_step "GPU check" check_gpu
if [ "${STEP_RESULTS[2]}" != "ok" ] && [ "${ALLOW_CPU:-0}" != "1" ]; then
    echo "No GPU available: stopping. Set ALLOW_CPU=1 to measure on the CPU anyway."
    write_summary
    exit 1
fi

DEFAULT_MODEL=$("$PYTHON" -c "from atai_agent import config; print(config.LLM_MODEL)")
MODELS="${MODELS:-$DEFAULT_MODEL}"

run_step "Tests" "$PYTHON" -m pytest -q -p no:cacheprovider
IFS=',' read -r -a MODEL_LIST <<< "$MODELS"
for model in "${MODEL_LIST[@]}"; do
    run_step "Model comparison: $model" compare_model "$model"
    if [ "$model" != "$DEFAULT_MODEL" ] && [ "${KEEP_MODELS:-0}" != "1" ]; then
        run_step "Delete weights: $model" delete_weights "$model"
    fi
done
run_step "Guardrail evaluation" "$PYTHON" scripts/evaluate_guardrails.py \
    --set tests/fixtures/guardrails/dev.jsonl --benchmark 300 --markdown "$RUN_DIR/guardrails.md"
run_step "Answer wording" measure_wording
run_step "Latency and memory" measure_latency
run_step "Disk use after the run" disk_use

write_summary
