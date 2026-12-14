#!/bin/bash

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

# Clear the environment from any previously loaded modules
module purge > /dev/null 2>&1
source ~/.bashrc 

echo Running on host `hostname`
echo Time is `date`
echo Directory is `pwd`
echo Slurm job NAME is $SLURM_JOB_NAME
echo Slurm job ID is $SLURM_JOBID
echo Number of task is $SLURM_NTASKS
echo Number of cpus per task is $SLURM_CPUS_PER_TASK

##cd $SLURM_SUBMIT_DIR
cd /groups/behroozi/hbowden/cocoa_sbu/Cocoa
conda activate cocoa_310
source start_cocoa.sh

export OMP_PROC_BIND=close
if [ -n "$SLURM_CPUS_PER_TASK" ]; then
  export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
else
  export OMP_NUM_THREADS=1
fi

mpirun -n ${SLURM_NTASKS} --oversubscribe --mca pml ob1 \
--mca btl vader,tcp,self --map-by numa:pe=${OMP_NUM_THREADS} \
 cobaya-run ./projects/roman_real/EXAMPLE_EMUL_MCMC2_DC1.yaml -r