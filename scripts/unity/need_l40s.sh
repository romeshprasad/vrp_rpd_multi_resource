# Sourced by the L40S jobs: stop on any other GPU, so that timings stay comparable.
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | sort -u)
[[ "$gpu_name" == *L40S* && $(wc -l <<< "$gpu_name") == 1 ]] || { echo "need an L40S, got: $gpu_name"; exit 1; }
