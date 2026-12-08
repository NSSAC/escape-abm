# Howto setup Jupyter Lab for local ESCAPE development

The following commands work on relatively new Linux and MacOS systems.
For this setup we shall use the Conda package manager from Miniforge.

```sh
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh
```

Once setup is done, make sure that your conda config `$HOME/.condarc` contains the following:

```
channels:
    - conda-forge
anaconda_upload: false
auto_activate_base: false
```

Create and activate a conda environment.

```sh
conda create -n escape python=3.12 nodejs=20 jupyterlab=4 cmake ninja hdf5
conda activate escape
```

ESCAPE requires a C++ compiler to work.
If you do not have a C++ compiler installed,
you can install `gcc` or `clang` in your conda environment using the following commands:

For Linux systems:
```sh
conda install gxx_linux-64
conda deactivate
conda activate escape
```

For MacOS systems:
```sh
conda install clangxx_osx-64
conda deactivate
conda activate escape
```

Install jupyterlab_esl (for ESL file type support),
escape_abm (for ESL language server),
jupyterlab-lsp (for allowing Jupyter Lab to use the language server),
and plotly (for the plots in the example notebook).

```sh
pip install jupyterlab_esl escape_abm jupyterlab-lsp plotly "pygls>=2" "polars<2"
```

Configure jupyterlab-lsp.
Locate ESCAPE command line frontend and note it down.

```sh
which esc
```
```
/path/to/miniforge3/envs/escape/bin/esc
```

Make sure that the configuration directory exists.
```sh
mkdir -p $HOME/.jupyter/jupyter_server_config.d
```

Create the jupyterlab-lsp config file `$HOME/.jupyter/jupyter_server_config.d/esl-ls.json`  with the following contents:
```json
{
    "LanguageServerManager": {
        "language_servers": {
            "escape": {
                "version": 2,
                "argv": [
                    "/path/to/miniforge3/envs/escape/bin/esc",
                    "language-server",
                    "io-server"
                ],
                "languages": [
                    "esl"
                ],
                "mime_types": [
                    "text/esl"
                ]
            }
        }
    }
}
```

Replace `/path/to/miniforge3/envs/escape/bin/esc` with
the real path of the `esc` executable.

Jupyter Lab is now configured to open ESL files.
Start Jupyter Lab using the following command:

```sh
jupyter lab
```

## Next steps

Check out the `run-example1.ipynb` notebook in the `examples` directory
in the newly opened jupyter lab to see how to use ESCAPE.

## Known Issues

If your Jupyter kernel keeps crashing on a Apple Mac
the cause can be an incompatibility with `polars`.
You can try using the long term release version of polars.

```sh
pip uninstall polars
pip install polars-lts-cpu
```

