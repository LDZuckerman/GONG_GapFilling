#!/bin/bash
   
#SBATCH --account=ucb520_asc3 # To use additional resources
#SBATCH --output=../../Jobs/Job-%j.out
#SBATCH --nodes=1           # number of nodes to request  
##SBATCH --mem=50G  # Default ~3.1G
#SBATCH --gres=gpu:1  #gpu:h200 # gpu:h200_3g.71gb:1  #gpu:1  # Different gres types have different amounts of VRAM; see https://curc.readthedocs.io/en/latest/clusters/alpine/alpine-hardware.html#available-gres-on-alpine

# Testing mode
##SBATCH --time=1:00:00 
##SBATCH --ntasks=21           # number of tasks (?) 
##SBATCH --partition=aa100 # amilan for cpu, ami100 for rocm gpu, aa100 for invidia gpu (see https://curc.readthedocs.io/en/latest/clusters/alpine/alpine-hardware.html#requesting-hardware-resources)
##SBATCH --qos=gpu-testing  #long # normal for up to 24hr, long for longer (but takes a long time to get resources)

# Normal mode
#SBATCH --time=23:00:00  #100:00:00
#SBATCH --ntasks=16  #20           # number of tasks (?) 
#SBATCH --partition=ah200 # aa100 # amilan for cpu, ami100 for rocm gpu, aa100 for invidia gpu (see https://curc.readthedocs.io/en/latest/clusters/alpine/alpine-hardware.html#requesting-hardware-resources)
#SBATCH --qos=gpu-normal  #long # normal for up to 24hr, long for longer (but takes a long time to get resources)
#SBATCH --exclude=c3gpu-c2-u23


gpu=True

module purge
module load miniforge # module load mambaforge/23.1.0-1
mamba activate pytorch241_cuda121 # pytorch241_rocm61 #_new_new #mamba activate pytorch241_rocm61
# module load rocm/6.1 # Load this only if using rocm gpus
export PYTHONNOUSERSITE=1

while getopts "f:c:" flag; do
 case $flag in
   f) expfile=$OPTARG;;
   c) continue_train=$OPTARG;;
 esac
done

echo "Running experiment with expfile $expfile and gpu=$gpu (continue_train=$continue_train)" 
python run_model.py -gpu $gpu -f $expfile -continue_train $continue_train

#####
# run from ../ with 'sbatch run_model_gpu.sh -f exp_todo/exp_file_UNet.json -c False'
# 'sbatch run_model_gpu.sh -f ../model_runs/UNet40n/exp_file.json -c False'
######

