#!/bin/bash
#SBATCH --job-name=ae-weights
#SBATCH --account=bsmfc
#SBATCH --partition=debug-gpu
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:59:00
#SBATCH --output=/gpfs/projects/acad/bsmfc/Obs/mastdb/vmangele/neptune/analysis/reports/ae-weights/logs/%x-%j.log
cd /gpfs/home/acad/ulg-mast/vmangele/neptune/.claude/worktrees/ae-weight-analysis/experiments/ae-weight-analysis
export PYTHONPATH=/gpfs/home/acad/ulg-mast/vmangele/neptune/.claude/worktrees/ae-weight-analysis
python "$@"
