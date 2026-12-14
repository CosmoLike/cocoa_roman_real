#!/bin/bash
# NN training sbatch for DC1 emulators.
# Trains one probe per array task: 0=cosmic_shear, 1=galaxy_galaxy_lensing, 2=galaxy_clustering
#
# NOTE: train_emulator.py has a bug — args.probe is referenced but --probe is not
# defined in its argparse. You may need to add the following to train_emulator.py:
#   parser.add_argument("--probe", dest="probe", type=str, required=True)
# Before running this sbatch.
#
# Also: the train/valid/test data file paths in dc1_nn_training.yaml need to be
# set for each probe. The sbatch dynamically passes them via --train_dvs etc.
# if train_emulator.py supports those args, otherwise edit dc1_nn_training.yaml directly.
#
# Submit as array job: sbatch --array=0-2 dc1_emu_nntrain.sbatch

#SBATCH --job-name=DC1NNTRAIN
#SBATCH --output=DC1NNTRAIN-%A_%a.out
#SBATCH --error=DC1NNTRAIN-%A_%a.out.err
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu_standard
#SBATCH --account=behroozi
#SBATCH --qos=user_qos_behroozi
#SBATCH --time=24:00:00

module purge > /dev/null 2>&1
source ~/.bashrc 

echo Running on host `hostname`
echo Time is `date`
echo Directory is `pwd`

cd /groups/behroozi/hbowden/cocoa_sbu/Cocoa
conda activate cocoa_310
source start_cocoa.sh

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

#declare -a probes=( 'cosmic_shear' 'galaxy_galaxy_lensing' 'galaxy_clustering' )
#declare -a fileroot=( 'emulators/nla_cosmic_shear' 'emulators/nla_ggl' 'emulators/nla_wtheta' )
#declare -a prefix=( 'dc1_cs' 'dc1_ggl' 'dc1_gc' )

probe='cosmic_shear'
fr='emulators/nla_cosmic_shear'
pfx='dc1_cs'

#probe='galaxy_galaxy_lensing'
#fr='emulators/nla_ggl'
#pfx='dc1_ggl'

#probe='galaxy_clustering'
#fr='emulators/nla_wtheta'
#pfx='dc1_gc'

#probe="${probes[$AID]}"
#fr="${fileroot[$AID]}"
#pfx="${prefix[$AID]}"

export rootprog="external_modules/code/emulators/emultrf/emultraining"

# Before running, edit dc1_nn_training.yaml to set the correct data file paths
# for the probe you're training, or pass them as arguments if supported.
${ROOTDIR}/.local/bin/python ${rootprog}/train_emulator.py \
  --yaml "projects/roman_real/emulators/dc1_nn_training.yaml" \
  --root "projects/roman_real/" \
  --fileroot "${fr}/" \
  --probe "${probe}" \
  --epochs 250 \
  --batchsize 512 \
  --learningrate 1e-3 \
  --weight_decay 1e-4 \
  --save_losses True \
  --mask False \
  --val_fraction 0.2
