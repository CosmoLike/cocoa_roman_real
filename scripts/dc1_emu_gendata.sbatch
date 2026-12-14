#!/bin/bash

#SBATCH --job-name=DC1GENDATA
#SBATCH --output=DC1GENDATA-%j.out
#SBATCH --error=DC1GENDATA-%j.out.err
#SBATCH --nodes=8
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=3
#SBATCH --partition=standard
#SBATCH --account=behroozi
#SBATCH --qos=user_qos_behroozi
#SBATCH --time=72:00:00

# Clear the environment from any previously loaded modules
module purge > /dev/null 2>&1
##module load slurm
source ~/.bashrc 


echo Running on host `hostname`
echo Time is `date`
echo Directory is `pwd`
echo Slurm job NAME is $SLURM_JOB_NAME
echo Slurm job ID is $SLURM_JOBID
echo Number of task is $SLURM_NTASKS
echo Number of cpus per task is $SLURM_CPUS_PER_TASK

# AID: 0=train, 1=val, 2=test
# Pass via: sbatch --export=ALL,AID=1 dc1_emu_gendata.sbatch
declare -i AID=${AID:-0}

# Navigate to Cocoa root (4 levels up from scripts/ directory)
#COCOA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"

#if [ -z "${ROOTDIR}" ]; then
#  sleep $(( 5 + AID*25 ))
#  cd "${COCOA_ROOT}"
#  conda activate cocoa_310
#  source start_cocoa.sh
#else
#  cd "${ROOTDIR}"
#fi

##cd $SLURM_SUBMIT_DIR
cd /groups/behroozi/hbowden/cocoa_sbu/Cocoa
source /opt/ohpc/pub/apps/anaconda/2024.06/etc/profile.d/conda.sh
conda activate cocoa_310
export CONDA_PREFIX=/groups/behroozi/hbowden/anaconda/envs/cocoa_310
source start_cocoa.sh

export OMP_PROC_BIND=close
if [ -n "$SLURM_CPUS_PER_TASK" ]; then
  export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
else
  export OMP_NUM_THREADS=1
fi

# ---------------------------------------------------------------------------
# Array layout: 3 probes x 3 splits = 9 array tasks (0-8)
# probe index j = AID / 3
# split index k = AID % 3
# ---------------------------------------------------------------------------
#declare -i NY=3
#declare -a temp=( "256" "128" "128" )
#declare -a mode=( 'train' 'val' 'test' )
#declare -a nparams=( '1500000' '50000' '50000' )

#declare -a datavsfile=( 'dc1_takahashi_cs_dvs_'
#                        'dc1_takahashi_ggl_dvs_'
#                        'dc1_takahashi_gc_dvs_' )
#declare -a paramfile=( 'dc1_params_takahashi_cs_'
#                       'dc1_params_takahashi_ggl_'
#                       'dc1_params_takahashi_gc_' )
#declare -a failfile=( 'dc1_params_failed_takahashi_cs_'
#                      'dc1_params_failed_takahashi_ggl_'
#                      'dc1_params_failed_takahashi_gc_' )
#declare -a yaml=( 'dc1_takahashi_cs_CNN.yaml'
#                  'dc1_takahashi_ggl_CNN.yaml'
#                  'dc1_takahashi_gc_CNN.yaml' )
#declare -a fileroot=( 'emulators/nla_cosmic_shear'
#                      'emulators/nla_ggl'
#                      'emulators/nla_wtheta' )

#declare -i i=$(( AID / NY ))
#declare -i j=$(( AID % NY ))
#(( i < ${#datavsfile[@]} )) || exit 0

declare -a temp=(    "512"   "256"   "256" )
declare -a mode=(    "train" "val"   "test" )
declare -a nparams=( "1000000"  "50000"   "50000"  )

#datavsfile="dc1_cs_dvs_"
#paramfile="dc1_params_cs_"
#failfile="dc1_params_failed_cs_"
#yaml="dc1_takahashi_cs_CNN.yaml"
#fileroot="emulators/nla_cosmic_shear"

#datavsfile="dc1_ggl_dvs_large_"
#paramfile="dc1_params_ggl_large_"
#failfile="dc1_params_failed_ggl_large_"
#yaml="dc1_takahashi_ggl_CNN.yaml"
#fileroot="emulators/nla_ggl"

#datavsfile="dc1_gc_dvs_large_"
#paramfile="dc1_params_gc_large_"
#failfile="dc1_params_failed_gc_large_"
#yaml="dc1_takahashi_gc_CNN.yaml"
#fileroot="emulators/nla_wtheta"

datavsfile="dc1_3x2pt_dvs_"
paramfile="dc1_params_3x2pt_"
failfile="dc1_params_failed_3x2pt_"
yaml="dc1_takahashi_3x2pt_CNN.yaml"
fileroot="emulators/nla_3x2pt"


# Increase MPI message size limits
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export OMPI_MCA_btl_sm_eager_limit=16384
export OMPI_MCA_btl_openib_eager_limit=16384

# Run with MPI processes across nodes
"${CONDA_PREFIX}/bin/mpirun" -n ${SLURM_NTASKS} \
  -x PATH -x LD_LIBRARY_PATH -x CONDA_PREFIX -x ROOTDIR -x OMP_NUM_THREADS \
  --bind-to none \
  --mca btl tcp,self --mca pml ^ucx \
  "${ROOTDIR}/.local/bin/python" -u ./external_modules/code/emulators/emultrf/emultraining/dataset_generator_lensing.py \
    --root projects/roman_real/ \
    --fileroot "${fileroot}" \
    --nparams "${nparams[$AID]}" \
    --temp "${temp[$AID]}" \
    --yaml "${yaml}" \
    --datavsfile "${datavsfile}""${mode[$AID]}" \
    --paramfile "${paramfile}""${mode[$AID]}" \
    --failfile "${failfile}""${mode[$AID]}" \
    --unif 0 \
    --chain 0 \
    --maxcorr 0.15 \
    --loadchk 1 \
    --freqchk 10000

