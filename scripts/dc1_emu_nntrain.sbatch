#!/bin/bash
# -----------------------------------------------------------------------------
# Train the DC1 per-probe MLP emulators (one array task per probe):
#   0 = cosmic_shear, 1 = galaxy_galaxy_lensing, 2 = galaxy_clustering
#
# Submit from the Cocoa root directory:
#   sbatch --array=0-2 ./projects/roman_real/scripts/dc1_emu_nntrain.sbatch
#
# Set EMU_DATA_PATH to the directory with the files listed in
# emulators/dc1_nn_training.yaml (default: projects/roman_real/chains/), e.g.
#   sbatch --array=0-2 --export=ALL,EMU_DATA_PATH=/path/to/emu_training_data \
#     ./projects/roman_real/scripts/dc1_emu_nntrain.sbatch
#
# Outputs (names set in dc1_nn_training.yaml): emulators/nla_*/dc1_*_MLP.{pt,h5}
# and dc1_*_MLP_losses.txt. Note: these overwrite the released models.
#
# The #SBATCH account/partition/qos lines below are site specific (UArizona).
# -----------------------------------------------------------------------------
#SBATCH --job-name=DC1NNTRAIN
#SBATCH --output=DC1NNTRAIN-%A_%a.out
#SBATCH --error=DC1NNTRAIN-%A_%a.out.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --partition=gpu_standard
#SBATCH --account=behroozi
#SBATCH --qos=user_qos_behroozi

echo Running on host `hostname`
echo Time is `date`
echo Directory is `pwd`

cd $SLURM_SUBMIT_DIR
if [ -z "${ROOTDIR}" ]; then
  sleep $(( 5 + ${SLURM_ARRAY_TASK_ID:-0}*25 )) # avoid simultaneous start_cocoa.sh
  conda activate ${COCOA_CONDA_ENV:-cocoa}
  source start_cocoa.sh
fi

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

declare -i AID=${SLURM_ARRAY_TASK_ID:-0}
declare -a probes=( 'cosmic_shear' 'galaxy_galaxy_lensing' 'galaxy_clustering' )
(( AID < ${#probes[@]} )) || { echo "array index must be 0-2"; exit 1; }

DATA_PATH="${EMU_DATA_PATH:-${ROOTDIR}/projects/roman_real/chains}"

# --val_fraction 0.0: validate on the independent validation file. The training
# data come from an autocorrelated MCMC chain, so a split of the training set
# is not an independent check. (The released models were trained with
# --val_fraction 0.2 before this was changed.)
"${ROOTDIR}/.local/bin/python" ./external_modules/code/emulators/emultrf/emultraining/train_emulator.py \
  --yaml projects/roman_real/emulators/dc1_nn_training.yaml \
  --probe "${probes[$AID]}" \
  --data_path "${DATA_PATH}" \
  --epochs 250 \
  --batchsize 512 \
  --learningrate 1e-3 \
  --weight_decay 1e-4 \
  --save_losses True \
  --mask False \
  --val_fraction 0.0
