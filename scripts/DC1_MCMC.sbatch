#!/bin/bash
# -----------------------------------------------------------------------------
# Run the emulated DC1 3x2pt MCMC (EXAMPLE_EMUL_MCMC_DC1.yaml), 4 chains.
# The emulators run on CPU (device: 'cpu' in the yaml).
#
# Submit from the Cocoa root directory:
#   sbatch ./projects/roman_real/scripts/DC1_MCMC.sbatch
#
# The #SBATCH account/partition/qos lines below are site specific (UArizona).
# -----------------------------------------------------------------------------
#SBATCH --job-name=DC1_MCMC
#SBATCH --output=DC1_MCMC-%A.out
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --ntasks-per-socket=2
#SBATCH --cpus-per-task=8
#SBATCH --time=120:00:00
#SBATCH --partition=high_priority
#SBATCH --qos=user_qos_behroozi
#SBATCH --account=behroozi

echo Running on host `hostname`
echo Time is `date`
echo Directory is `pwd`
echo Slurm job NAME is $SLURM_JOB_NAME
echo Slurm job ID is $SLURM_JOBID
echo Number of task is $SLURM_NTASKS
echo Number of cpus per task is $SLURM_CPUS_PER_TASK

cd $SLURM_SUBMIT_DIR
if [ -z "${ROOTDIR}" ]; then
  conda activate ${COCOA_CONDA_ENV:-cocoa}
  source start_cocoa.sh
fi

export OMP_PROC_BIND=close
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

# -r resumes from an existing chain with the same output root
"${CONDA_PREFIX}"/bin/mpirun -n ${SLURM_NTASKS} --oversubscribe --mca pml ob1 \
  --mca btl vader,tcp,self --map-by numa:pe=${OMP_NUM_THREADS} \
  cobaya-run ./projects/roman_real/EXAMPLE_EMUL_MCMC_DC1.yaml -r
