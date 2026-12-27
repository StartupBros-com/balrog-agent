#!/bin/bash
# The scored run: BALROG's own eval.py, default config, all 255 episodes.
#   BALROG=/path/to/BALROG ./final.sh <model> [low|medium|high|xhigh] [options for eval.py]
#   SMOKE=1 BALROG=... ./final.sh <model>    one episode per task of every game, only to test the set-up
#   BALROG=... ./final.sh none               the same 255 episodes with no model: fixed rules pick the tools
# BALROG is an installed BALROG with its TextWorld games, and `python` must be the one it is installed in.
# That folder is not changed: the run uses a clean copy of the commit our entry was scored on, in runs/<name>.
# The options are BALROG's own, to play a part: envs.names=nle-minihack eval.num_episodes.nle=2. What is said at
# the end then counts the games left out as missing.
# The model's key comes from the environment (hov_agent/llm.py says which one). CAP is the dollar cap at list
# price: a run that hits it loses episodes. WORKERS is how many games are played at once.
{  # read whole before it starts: a run takes a while, and bash would trip over an edit made meanwhile
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
MODEL=${1:?model}; THINK=${2:-low}
REV=b7afe79e3e4265811cfa985ed7c95c4d1a11e3f5
BALROG=$(cd "${BALROG:?set BALROG to the folder of an installed BALROG}" && pwd)
[ -d "$BALROG/tw_games" ] || { echo "final.sh: no tw_games in $BALROG: run balrog-post-install there first" >&2; exit 2; }
KIND=final; EXTRA=("${@:3}")
if [ -n "$SMOKE" ]; then
  KIND=smoke
  for e in nle minihack babyai crafter babaisai textworld; do EXTRA+=("eval.num_episodes.$e=1"); done
fi
CLIENT=openai; case $MODEL in gemini*) CLIENT=gemini;; grok*) CLIENT=xai;; esac
RUN=$HERE/runs/$KIND-$MODEL-$THINK-$(date -u +%m%d%H%M%S)
mkdir -p "$HERE/runs"
mkdir "$RUN"
git clone -q "$BALROG" "$RUN/BALROG"
git -C "$RUN/BALROG" checkout -q $REV
ln -s "$BALROG/tw_games" "$RUN/BALROG/tw_games"
cp "$HERE/custom.py" "$RUN/BALROG/balrog/agents/custom.py"
export PYTHONPATH=$RUN/BALROG:$HERE HOV_TRACE_DIR=$RUN/traces HOV_SPEND_FILE=$RUN/spend.json HOV_SPEND_CAP=${CAP:-150} HOV_THINKING=$THINK HOV_PATIENCE=${HOV_PATIENCE:-14400}
unset HOV_AUTOPILOT
[ "$MODEL" != none ] || export HOV_AUTOPILOT=1
cd "$RUN/BALROG"
python -c "import balrog, hov_agent; print(balrog.__file__, hov_agent.__file__)"
# a wrong model name or a missing key stops the run here; this builds a request and sends nothing
[ "$MODEL" = none ] || python -c "import sys; from hov_agent.llm import make_model; make_model(sys.argv[1]).request('')" "$MODEL"
echo "playing in $RUN"
python eval.py agent.type=custom "client.client_name=$CLIENT" client.base_url=null "client.model_id=$MODEL" "eval.num_workers=${WORKERS:-16}" "eval.output_dir='$RUN/results'" "${EXTRA[@]}" > "$RUN/stdout.txt" 2>&1 || echo "eval.py failed, see $RUN/stdout.txt"
if [ -n "$SMOKE" ] || [ "$MODEL" = none ]; then
  sed -n '/Summary of Results/,$p' "$RUN/stdout.txt"
  # check_run.py in this version knows full runs of a model only
  python - "$RUN/results" "$MODEL" "$([ -n "$SMOKE" ] && echo 58 || echo 255)" <<'PY'
import json, pathlib, sys
folder, model, want = sys.argv[1:]
played = [json.loads(p.read_text()) for p in pathlib.Path(folder).rglob("*_run_*.json")]
silent = sum(not e["output_tokens"] for e in played) if model != "none" else 0
print(f"{len(played)} of {want} episodes finished, {silent} without an answer from the model")
bad = len(played) != int(want) or silent
print("NOT COMPLETE" if bad else "ALL PLAYED, not checked further")
sys.exit(bool(bad))
PY
else
  python "$HERE/check_run.py" "$RUN"/results/*
fi
exit
}
