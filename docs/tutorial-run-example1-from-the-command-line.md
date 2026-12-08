# Tutorial: Run example 1 from the command line

In this tutorial,
you build and run the example 1 simulation
with the `esc` command line tool.
Example 1 simulates an epidemic in a school
and the effect of in-school interventions.

At the end of the tutorial, you have:

* a simulator program that ESCAPE made from an ESL file,
* a simulation input file that holds the contact network,
* a simulation output file,
* CSV files that hold the results.

## Step 1: Install Miniforge

If you already have Conda setup, go to step 2.

```sh
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh
```

## Step 2: Create a Conda environment

Create the `escape` environment for python, the build tools,
the HDF5 library and a C++ compiler.

```sh
conda create -n escape -c conda-forge python=3.12 cmake ninja hdf5 gxx_linux-64
conda activate escape
```

Install ESCAPE in the environment.

```sh
pip install escape_abm "pygls>=2" "polars<2"
```

Make sure that the `esc` command works.

```sh
esc --help
```

The output starts with the following lines:

```
Usage: esc [OPTIONS] COMMAND [ARGS]...

  ESCAPE: Epidemic Simulator Compiler and Programming Environment
```

If you followed the guide
[Howto setup Jupyter Lab for local ESCAPE development](howto-setup-jupyterlab-locally.md),
you already have an `escape` environment that you can use.

## Step 3: Download the example files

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

## Step 4: Prepare the build of the simulator

ESCAPE uses CMake to build the simulator.
Tell CMake to use Ninja as its build tool.

```sh
export CMAKE_GENERATOR=Ninja
```

You must run this `export` command again in each new terminal.

Prepare the build in the folder `simulator`.

```sh
esc codegen-openmp prepare -s example1.esl -g simulator
```

The command writes the file `simulator/CMakeLists.txt` and runs CMake.
CMake finds the HDF5 library and the compiler,
and downloads the C++ library `fmt`.
The output ends with the following line:

```
-- Build files have been written to: /home/<user>/escape-tutorial/simulator/build
```

You run this step one time only.
If you change `example1.esl` later, you do not need to run it again.
CMake picks up the changes automatically.

## Step 5: Build the simulator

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

## Step 6: Prepare the simulation input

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

The node and edge files can also be CSV files.
Their column names must match the node and edge tables in the ESL file.

## Step 7: Run the simulation

The simulator reads its configuration from environment variables.
Run the simulation for 100 ticks (days).

```sh
INPUT_FILE=input.h5 OUTPUT_FILE=output.h5 NUM_TICKS=100 ./simulator/build/simulator_openmp
```

The output starts with the configuration of the run:

```
### num_threads = 22
### enable_hybrid_learning = 1
### enable_day_30_antigen_test = 1
### enable_day_30_pcr_test = 0
### transmissibility_scale = 0.3
### num_ticks = 100
### input_file = input.h5
### output_file = output.h5
### num_nodes = 83313
### num_edges = 3269342
```

Then the simulator prints one line for each tick.
The number of threads is equal to the number of CPU cores of your computer.

## Step 8: Extract the results

The output file `output.h5` is an HDF5 file.
Extract its contents to CSV files.

```sh
esc process-output extract-all -s example1.esl -o output.h5
```

The command makes five CSV files:

* `summary.csv`: the number of persons in each state, for each tick.
* `transitions.csv`: each change of the state of a person.
* `transmissions.csv`: each transmission of the disease along an edge.
* `interventions.csv`: the interventions that started.
* `statistics.csv`: the statistics that the ESL file defines.

Look at the last line of the summary.

```sh
tail -1 summary.csv
```

The columns are the states S, E, Ipresymp, Isymp, Iasymp and R,
then the tick.
The output is similar to the following line:

```
15521,1,0,2,1,67788,99
```

The simulation is random,
so your numbers are a little different.

## Step 9: Change a runtime configuration value

The lines that start with `config` in `example1.esl`
define the configuration variables of the simulation.
For example:

```
config transmissibility_scale: float = 0.3
```

To change a configuration variable for one run,
set an environment variable with the same name in upper case.
Run the simulation again with a lower transmissibility.

```sh
INPUT_FILE=input.h5 OUTPUT_FILE=output-low.h5 NUM_TICKS=100 TRANSMISSIBILITY_SCALE=0.1 ./simulator/build/simulator_openmp
esc process-output extract-summary -s example1.esl -o output-low.h5 -so summary-low.csv
tail -1 summary-low.csv
```

More persons stay in the state S (susceptible),
for example:

```
37123,186,93,263,162,45486,99
```

For a variable of type `bool`, use `1` for true and `0` for false,
for example `ENABLE_HYBRID_LEARNING=0`.
When you change a configuration value,
you do not have to build the simulator again.

## Step 10: Change the simulation

Open `example1.esl` in a text editor,
and change the default value of `transmissibility_scale` from `0.3` to `0.2`.
Then build the simulator again.

```sh
cmake --build simulator/build
```

CMake sees that `example1.esl` changed,
and translates and compiles it again.
Run the simulation again, as in step 7.
The line `### transmissibility_scale = 0.2` shows the new default value.
