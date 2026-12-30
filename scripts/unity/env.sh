# Sourced by the jobs. Unity module names: `module avail cuda`, `module avail cmake`.
if command -v module >/dev/null 2>&1; then
    module load cuda/12.8 2>/dev/null || module load cuda/12.6 2>/dev/null || module load cuda 2>/dev/null || true
    module load cmake 2>/dev/null || true
fi
command -v nvcc >/dev/null || { echo "nvcc not found: load a CUDA >= 12 module"; exit 1; }
command -v cmake >/dev/null || { echo "cmake not found: load a CMake module"; exit 1; }
echo "host $(hostname)  $(date)"
nvidia-smi --query-gpu=index,name,memory.used --format=csv 2>/dev/null || true
