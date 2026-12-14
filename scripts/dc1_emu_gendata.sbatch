#!/bin/bash
# -----------------------------------------------------------------------------
# Generate DC1 3x2pt training / validation / test data vectors for the
# emulators (one array task per split):
#   0 = train (T=512, 1e6 samples), 1 = val (T=256, 5e4), 2 = test (T=256, 5e4)
#
# Submit from the Cocoa root directory:
#   sbatch --array=0-2 ./projects/roman_real/scripts/dc1_emu_gendata.sbatch
#
# Outputs go to projects/roman_real/chains/:
#   dc1_3x2pt_dvs_<split>_3x2_<T>.npy, dc1_params_3x2pt_<split>_3x2_<T>.1.txt
#   (+ .covmat/.ranges/.paramnames) and dc1_params_failed_3x2pt_<split>_3x2_<T>.txt
#
# The #SBATCH account/partition/qos lines below are site specific (UArizona).
# -----------------------------------------------------------------------------
#SBATCH --job-name=DC1GENDATA
#SBATCH --output=DC1GENDATA-%A_%a.out
#SBATCH --error=DC1GENDATA-%A_%a.out.err
#SBATCH --nodes=8
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=3
#SBATCH --time=72:00:00
#SBATCH --partition=standard
#SBATCH --account=behroozi
#SBATCH --qos=user_qos_behroozi

echo Running on host `hostname`
echo Time is `date`
echo Directory is `pwd`
echo Slurm job NAME is $SLURM_JOB_NAME
echo Slurm job ID is $SLURM_JOBID
echo Number of task is $SLURM_NTASKS
echo Number of cpus per task is $SLURM_CPUS_PER_TASK

cd $SLURM_SUBMIT_DIR
if [ -z "${ROOTDIR}" ]; then
  sleep $(( 5 + ${SLURM_ARRAY_TASK_ID:-0}*25 )) # avoid simultaneous start_cocoa.sh
  conda activate ${COCOA_CONDA_ENV:-cocoa}
  source start_cocoa.sh
fi

export OMP_PROC_BIND=close
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

declare -i AID=${SLURM_ARRAY_TASK_ID:-0}
declare -a mode=(    "train"   "val"   "test"  )
declare -a temp=(    "512"     "256"   "256"   )
declare -a nparams=( "1000000" "50000" "50000" )
(( AID < ${#mode[@]} )) || { echo "array index must be 0-2"; exit 1; }

# MPI message size limits
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export OMPI_MCA_btl_sm_eager_limit=16384
export OMPI_MCA_btl_openib_eager_limit=16384

"${CONDA_PREFIX}/bin/mpirun" -n ${SLURM_NTASKS} \
  -x PATH -x LD_LIBRARY_PATH -x CONDA_PREFIX -x ROOTDIR -x OMP_NUM_THREADS \
  --bind-to none \
  --mca btl tcp,self --mca pml ^ucx \
  "${ROOTDIR}/.local/bin/python" -u ./external_modules/code/emulators/emultrf/emultraining/dataset_generator_lensing.py \
    --root projects/roman_real/ \
    --fileroot emulators/nla_3x2pt \
    --yaml dc1_takahashi_3x2pt.yaml \
    --nparams "${nparams[$AID]}" \
    --temp "${temp[$AID]}" \
    --datavsfile "dc1_3x2pt_dvs_${mode[$AID]}" \
    --paramfile "dc1_params_3x2pt_${mode[$AID]}" \
    --failfile "dc1_params_failed_3x2pt_${mode[$AID]}" \
    --unif 0 \
    --chain 0 \
    --maxcorr 0.15 \
    --loadchk 1 \
    --freqchk 10000
