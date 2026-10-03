set -e
ENVPROBE_ROOT="${ENVPROBE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$ENVPROBE_ROOT"

: "${OPENAI_API_KEY:?Please set OPENAI_API_KEY before running}"

mkdir -p experiments logs

python -m src.scripts.run_main \
    --registry experiments/cells_registry.csv \
    --layer r3_stage_d --prefix r3_stage_d \
    --parallel 8 2>&1 | tee logs/r3_stage_d_run.log

python -m src.scripts.run_main \
    --registry experiments/cells_registry.csv \
    --layer r3_stage_d_ablation --prefix r3_stage_d_ablation \
    --parallel 8 2>&1 | tee logs/r3_stage_d_ablation_run.log

python -m src.scripts.run_main \
    --registry experiments/cells_registry.csv \
    --layer r3_stage_d_tw --prefix r3_stage_d_tw \
    --parallel 6 2>&1 | tee logs/r3_stage_d_tw_run.log

python analysis/r3_stage_d_stats.py
python analysis/r3_render_md.py

echo ""
echo "Done. Main result in analysis/stat_results_r3_final.md"
