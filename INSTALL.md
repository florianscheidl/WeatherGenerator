```
# Make sure you have a recent version of gcc in your environment
# Make sure your python includes cpython (if you do not use uv's python)

# install uv 
# Suggested solution for HPC systems:
%>curl -LsSf https://astral.sh/uv/install.sh | sh
 
# git clone / fork WeatherGenerator repo
%>cd WeatherGenerator
%>./scripts/actions.sh sync
 
 
%>uv run train
```

## Transformer Engine on JUPITER

After syncing the GPU environment with `uv sync --all-packages --extra gpu`,
run this from the checkout on JUPITER:

```bash
./scripts/install_transformer_engine_jupiter.sh
```

The installer uses Python 3.12, PyTorch 2.9.1+cu126 and the JUPITER CUDA 12
module from `Stages/2025`. To install into a Slurm scratch environment, pass
its `bin/python` as the first argument. Set `UV_PATH` if your launcher uses
a specific `uv` executable.

Run the installer after the final `uv sync` for that environment. Load
`Stages/2025` and `CUDA/12` in the job before importing Transformer Engine.
