#!/usr/bin/env bash
#SBATCH --account=exaww
#SBATCH --partition=booster
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=4          # 1 rank per GPU
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --distribution=block:block    # ensure rank0 starts on first node
#SBATCH -D /p/scratch/exaww/chatterjee1/algoearth/codes/
#SBATCH -o /p/scratch/exaww/chatterjee1/algoearth/codes/logs/%x_%j.out
#SBATCH -e /p/scratch/exaww/chatterjee1/algoearth/codes/logs/%x_%j.err

set -euo pipefail
source /p/project1/exaww/chatterjee1/juwels_env_2024/activate.sh
mkdir -p /p/scratch/exaww/chatterjee1/algoearth/codes/logs

# Threads & comms
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-6}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=INFO
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME=ib0     # NCCL over IB
export GLOO_SOCKET_IFNAME=ib0     # TCP store over IB
export GLOO_USE_TCP_IPV6=0        # avoid IPv6 binds

# Master = first node (IPv4), unique port per job
MASTER_HOST=$(scontrol show hostnames "$SLURM_NODELIST" | head -n1)
MASTER_ADDR=$(getent ahostsv4 "$MASTER_HOST" | awk 'NR==1{print $1}')
export MASTER_ADDR=${MASTER_ADDR:-$MASTER_HOST}
export MASTER_PORT=$((29500 + SLURM_JOB_ID % 1000))

echo "Nodes=$SLURM_NODELIST"
echo "MASTER_ADDR=$MASTER_ADDR MASTER_PORT=$MASTER_PORT WORLD_SIZE=$SLURM_NTASKS"

# Helpful placement print (keeps you sane)
srun -l bash -lc 'echo "rank=$SLURM_PROCID local=$SLURM_LOCALID node=$(hostname) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"'

# Launch all ranks; **only rank0** will bind the TCP store
srun --ntasks-per-node=4 --cpu-bind=none --kill-on-bad-exit=1 \
  python -u /p/scratch/exaww/chatterjee1/algoearth/codes/msg108_SSL_allncfiles.py \
    --dist_url tcp://${MASTER_ADDR}:${MASTER_PORT}
