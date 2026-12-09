#!/usr/bin/env bash
# Examples:
#   bash scripts/run/run_lambda0_basic.sh --task G1WholebodyTableApplePickTeleop \
#       --num-episodes 25 --save-video --video-fps 30
#   HUMANO_LAMBDA0_PORT=23186 HUMANO_POLICY_PORT=23185 HUMANO_RUN_DIR=... \
#       bash scripts/run/run_lambda0_basic.sh --task TASK --episode-start 0 --num-episodes 1 --seed 42 --save-video
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
task=G1WholebodyGroundBottlePickTeleop
# Forward humano-eval options such as --save-video and --video-fps unchanged.
eval_args=()
while (( $# )); do
    case "$1" in
        --task)
            if [[ $# -lt 2 || -z "$2" || "$2" == -* ]]; then
                printf 'Usage: %s [--task TASK] [evaluation options]\n' "$0" >&2
                exit 2
            fi
            task="$2"
            shift 2
            ;;
        *)
            eval_args+=("$1")
            shift
            ;;
    esac
done
if [[ ! "$task" =~ ^[A-Za-z0-9_]+$ ]]; then
    printf 'Invalid Basic task name: %s\n' "$task" >&2
    exit 2
fi
checkpoint="$PWD/checkpoints/lambda0-humano100-100k"
dataset="$PWD/data/eval/id/basic/$task"
normalization="$checkpoint/data_bundle/stats/humano_basic__$task.json"
output="${HUMANO_RUN_DIR:-$PWD/runs/evals/lambda0/id/$task-$(date +%Y%m%d-%H%M%S)}"
lambda_port="${HUMANO_LAMBDA0_PORT:-22086}"
policy_port="${HUMANO_POLICY_PORT:-22085}"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
export LAMBDA0_URL="http://127.0.0.1:$lambda_port"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HUMANO_EVAL_INSTRUCTION_SOURCE=data
export HUMANO_SONIC_MODE=native
export MUJOCO_GL="${MUJOCO_GL:-egl}"

if [[ ! -s "$checkpoint/model.safetensors" || ! -d "$dataset" ]]; then
    printf 'Expected the Lambda0 checkpoint at %s and the ID dataset at %s\n' \
        "$checkpoint" "$dataset" >&2
    exit 1
fi
if [[ ! -s "$normalization" ]]; then
    printf 'Missing Lambda0 normalization statistics: %s\n' "$normalization" >&2
    exit 1
fi

.venv/bin/python - "$lambda_port" "$policy_port" <<'PY'
import socket
import sys

ports = [int(port) for port in sys.argv[1:]]
if len(set(ports)) != len(ports) or any(not 1 <= port <= 65535 for port in ports):
    raise SystemExit("Choose two distinct ports between 1 and 65535.")
for port in ports:
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as error:
            raise SystemExit(f"Cannot bind 127.0.0.1:{port}: {error}") from error
PY

mkdir -p "$output"
lambda_pid=
policy_pid=

stop_services() {
    for pid in "$lambda_pid" "$policy_pid"; do
        if [[ -n "$pid" ]]; then
            kill "$pid" 2>/dev/null || true
        fi
    done
}
trap stop_services EXIT

wait_for_service() {
    local port="$1" pid="$2" log="$3"
    for ((attempt = 0; attempt < 180; attempt++)); do
        if ! kill -0 "$pid" 2>/dev/null; then
            tail -40 "$log" >&2
            return 1
        fi
        if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            return
        fi
        sleep 1
    done
    tail -40 "$log" >&2
    return 1
}

.venv-lambda0/bin/lambda0 serve --model "$checkpoint" --output "$output/lambda0" \
    --normalization "$normalization" \
    --default-embodiment-id 5 --default-action-space-id 5 \
    --device "${HUMANO_LAMBDA0_DEVICE:-cuda:0}" --host 127.0.0.1 --port "$lambda_port" \
    >"$output/lambda0.log" 2>&1 &
lambda_pid=$!
wait_for_service "$lambda_port" "$lambda_pid" "$output/lambda0.log"

.venv/bin/python -m humano.policy.server --adapter humano.policy.lambda0_adapter:load_policy \
    --checkpoint "$checkpoint" --host 127.0.0.1 --port "$policy_port" \
    >"$output/policy.log" 2>&1 &
policy_pid=$!
wait_for_service "$policy_port" "$policy_pid" "$output/policy.log"

.venv/bin/python -m dotenv -f .env run --no-override -- \
    .venv/bin/humano-eval "humano/$task-v0" remote --host 127.0.0.1 --port "$policy_port" \
    --sim-mode mujoco_isaac --data-dir "$dataset" --eval-dir "$output" \
    --headless --num-episodes 1 --num-workers 1 --success-criteria 0.9 \
    --time-budget-file configs/suites/basic.json "${eval_args[@]}" 2>&1 | tee "$output/evaluation.log"
