# Tutorial: Run example 1 on Rivanna

In this tutorial,
you build and run the example 1 simulation on Rivanna.
You use the `esc` command line tool and Slurm jobs.
Example 1 simulates an epidemic in a school
and the effect of in-school interventions.

At the end of the tutorial, you have:

* a simulator program that ESCAPE made from an ESL file,
* a simulation input file that holds the contact network,
* a Slurm batch script that runs the simulation,
* CSV files that hold the results.

## Before you start

You need:

* an account on Rivanna,
* an allocation, which is the account that Slurm charges for your jobs,
* an SSH client on your computer.

In the commands below,
replace `<username>` with your Rivanna user name.
Replace `<allocation>` with the name of your allocation.

## Step 1: Log in to Rivanna

```sh
ssh <username>@rivanna.hpc.virginia.edu
```

To see the names of your allocations, run the following command.

```sh
allocations
```

## Step 2: Start an interactive job

Do the setup and the build on a compute node, not on the login node.
Start an interactive job with 4 CPU cores for 2 hours.

```sh
ijob -A <allocation> -p interactive -c 4 --mem=16G -t 02:00:00
```

When the job starts, you get a shell on a compute node.
Do steps 3 to 7 in this shell.

## Step 3: Create a Conda environment

Rivanna gives Conda through the `miniforge` module.
Load the module.

```sh
module load miniforge
```

A Conda environment is a folder that holds a set of packages.
The `escape` environment holds Python, the build tools,
the HDF5 library and a C++ compiler.

```sh
conda create -n escape -c conda-forge python=3.12 cmake ninja hdf5 gxx_linux-64
conda activate escape
```

If `conda activate` fails with a message about `conda init`,
load the shell functions of Conda and activate the environment again.

```sh
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate escape
```

Install ESCAPE in the environment.

```sh
pip install escape_abm "pygls>=2" "polars<2"
```

ESCAPE does not work with polars 2,
so the command installs an older version of polars.

Make sure that the `esc` command works.

```sh
esc --help
```

The output starts with the following lines:

```
Usage: esc [OPTIONS] COMMAND [ARGS]...

  ESCAPE: Epidemic Simulator Compiler and Programming Environment
```

## Step 4: Download the example files

Make a folder for the tutorial,
and download the three files of example 1 into it.

```sh
mkdir -p ~/escape-tutorial
cd ~/escape-tutorial
wget https://raw.githubusercontent.com/NSSAC/escape-abm/main/examples/example1.esl
wget https://raw.githubusercontent.com/NSSAC/escape-abm/main/examples/nodes.parquet
wget https://raw.githubusercontent.com/NSSAC/escape-abm/main/examples/edges.parquet
```

The files are:

* `example1.esl`: the simulation, written in ESL (the ESCAPE language).
* `nodes.parquet`: the nodes of the contact network.
  Each node is one person.
* `edges.parquet`: the edges of the contact network.
  Each edge is a contact between two persons.

## Step 5: Prepare the build of the simulator

ESCAPE uses CMake to build the simulator.
Tell CMake to use Ninja as its build tool,
and prepare the build in the folder `simulator`.

```sh
export CMAKE_GENERATOR=Ninja
esc codegen-openmp prepare -s example1.esl -g simulator
```

The command writes the file `simulator/CMakeLists.txt` and runs CMake.
CMake finds the HDF5 library and the compiler,
and downloads the C++ library `fmt`.
The output ends with the following line:

```
-- Build files have been written to: /home/<username>/escape-tutorial/simulator/build
```

You run this step one time only.

## Step 6: Build the simulator

```sh
cmake --build simulator/build
```

CMake runs `esc` to translate `example1.esl` to C++,
then compiles the C++ code.
The output can show some compiler warnings.
The last line of the output is:

```
[6/6] Linking CXX executable simulator_openmp
```

The simulator is the program `simulator/build/simulator_openmp`.

## Step 7: Prepare the simulation input

The simulator reads the contact network from one HDF5 file.
Make this file from the node and edge files.

```sh
esc prepare-input -s example1.esl -n nodes.parquet -e edges.parquet -i input.h5
```

The output ends with the following lines:

```
Creating input file.
Input file created successfully.
```

The setup is complete.
Leave the interactive job.

```sh
exit
```

## Step 8: Write the batch script

A batch script is a shell script that Slurm runs on a compute node.
The lines that start with `#SBATCH` tell Slurm what the job needs.

On the login node, create the file `~/escape-tutorial/run-example1.sh`
with the following contents.

```sh
#!/bin/bash
#SBATCH -p standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH -t 00:30:00

# Stop at the first command that fails.
set -eo pipefail

# The first argument is the name of the run.
# The results go into a folder with this name.
RUN_NAME="${1:-run1}"

module load miniforge
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate escape

cd ~/escape-tutorial

# Build the simulator again if example1.esl changed.
export CMAKE_GENERATOR=Ninja
cmake --build simulator/build

# Use one thread for each CPU core of the job.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

mkdir -p "$RUN_NAME"
INPUT_FILE=input.h5 OUTPUT_FILE="$RUN_NAME/output.h5" NUM_TICKS=100 \
    ./simulator/build/simulator_openmp

cd "$RUN_NAME"
esc process-output extract-all -s ../example1.esl -o output.h5
```

The job uses 8 CPU cores and 16 GB of memory on the `standard` partition,
for 30 minutes at most.

## Step 9: Run the simulation

Submit the batch script to Slurm.
The argument `run1` is the name of the run.

```sh
cd ~/escape-tutorial
sbatch -A <allocation> run-example1.sh run1
```

Slurm prints the ID of the job:

```
Submitted batch job <jobid>
```

Look at the state of your jobs.

```sh
squeue -u $USER
```

The column `ST` shows `PD` while the job waits,
and `R` while it runs.
When the job is not in the list, it is complete.

Slurm writes the output of the job to the file `slurm-<jobid>.out`.
Look at the first lines of this file.

```sh
head -15 slurm-<jobid>.out
```

The file shows the configuration of the run, for example:

```
### num_threads = 8
### enable_hybrid_learning = 1
### enable_day_30_antigen_test = 1
### enable_day_30_pcr_test = 0
### transmissibility_scale = 0.3
### num_ticks = 100
### input_file = input.h5
### output_file = run1/output.h5
### num_nodes = 83313
### num_edges = 3269342
```

If the job failed, the end of this file shows the error.

## Step 10: Look at the results

The folder `run1` holds the output file `output.h5`
and five CSV files:

* `summary.csv`: the number of persons in each state, for each tick.
* `transitions.csv`: each change of the state of a person.
* `transmissions.csv`: each transmission of the disease along an edge.
* `interventions.csv`: the interventions that started.
* `statistics.csv`: the statistics that the ESL file defines.

Look at the last line of the summary.

```sh
tail -1 run1/summary.csv
```

The columns are the states S, E, Ipresymp, Isymp, Iasymp and R,
then the tick.
The output is similar to the following line:

```
15521,1,0,2,1,67788,99
```

The simulation is random,
so your numbers are a little different.

## Step 11: Change a configuration value

The lines that start with `config` in `example1.esl`
define the configuration variables of the simulation.
For example:

```
config transmissibility_scale: float = 0.3
```

To change a configuration variable for one run,
set an environment variable with the same name in upper case.
Slurm gives the environment variables of your shell to the job.
Submit a run with a lower transmissibility, and give it the name `low`.

```sh
TRANSMISSIBILITY_SCALE=0.1 sbatch -A <allocation> run-example1.sh low
```

When the job is complete, look at the last line of its summary.

```sh
tail -1 low/summary.csv
```

More persons stay in the state S (susceptible),
for example:

```
37123,186,93,263,162,45486,99
```

For a variable of type `bool`, use `1` for true and `0` for false,
for example `ENABLE_HYBRID_LEARNING=0`.

## Step 12: Change the simulation

Open `~/escape-tutorial/example1.esl` in a text editor,
and change the default value of `transmissibility_scale` from `0.3` to `0.2`.
Then submit a new run.

```sh
sbatch -A <allocation> run-example1.sh edited
```

The batch script runs `cmake --build`,
which sees that `example1.esl` changed,
and translates and compiles it again.
The line `### transmissibility_scale = 0.2`
in the file `slurm-<jobid>.out` shows the new default value.
