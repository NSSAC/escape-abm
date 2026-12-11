# ESCAPE: Epidemic Simulator Compiler and Programming Environment

![A man running away from a virus](docs/escape-banner.webp "A man running away from a virus")

The *Epidemic Simulator Compiler and Programming Environment* or ESCAPE
is a framework for efficiently developing
high-performance agent based epidemic simulators.

ESCAPE uses a domain specific language
called the *Epidemic Simulator Language* or ESL,
which users have to use to define the epidemic simulations.
The ESL language provides domain specific constructs
to define compartmental disease models
and the structure of the contact networks
on top of which the disease propagate.
Additionally, ESL also includes general purpose programming constructs
&mdash; conditionals, loops, functions, variables, etc. &mdash;
and parallel constructs
&mdash; select, sample, apply, and reduce &mdash;
for describing interventions.

ESCAPE provides a compiler that converts
the epidemic simulators written in ESL into C++ or CUDA programs.
Simulators created with ESCAPE are high performance
parallel programs that run on multi-core CPU systems
or GPU based systems.
The ESCAPE compiler itself is written in Python.

## Documentation

* [Tutorial: Run example 1 from the command line](docs/tutorial-run-example1-from-the-command-line.md)
* [Tutorial: Run example 1 on Rivanna](docs/tutorial-run-example1-on-rivanna.md)
* [Howto setup Jupyter Lab for local ESCAPE development](docs/howto-setup-jupyterlab-locally.md)
* [Editor support for Neovim, Emacs and Visual Studio Code](editor-support/README.md)
* [Example 1: In-school NPIs](examples/run-example1.ipynb)
* [ESCAPE model repository](https://github.com/NSSAC/escape-abm-models)
