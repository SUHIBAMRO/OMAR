# GPU utilisation log for every GPU job script (figures rule, 25 Dec 2026). Paste after the precheck:
#   nvidia-smi writes one line every 10 s; the log is fetched with the results and drawn by
#   python -m omar_pfem.verification_agent.round_figures gpu gpu_<job>_<index>.csv
GPULOG=~/OMAR_z/Practical_Examples/gpu_${LSB_JOBNAME%%[*}_${LSB_JOBINDEX:-0}_${LSB_JOBID:-0}.csv
# 27 Dec 2026: nvidia-smi logs EVERY GPU of the node (one line each per instant); the first line records which GPU
# LSF gave this job, so round_figures.gpu can mark it (it also checks which GPU was idle at the start).
echo "# CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}" > "$GPULOG"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits -l 10 >> "$GPULOG" 2>/dev/null &
GPULOG_PID=$!
trap 'kill $GPULOG_PID 2>/dev/null' EXIT
