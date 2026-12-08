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

On JUPITER (aarch64), the `gpu` extra installs Transformer Engine 2.12.0. Its PyTorch extension
comes from a wheel built on JUPITER against the pinned torch 2.9.1+cu126, for sm_90:
`/e/project1/weatherai/wheels/transformer_engine_torch-2.12.0-cp312-cp312-linux_aarch64.whl`,
with a `BUILD-INFO.txt` next to it that records how. `uv lock` therefore works only where that
file exists.

`scripts/install_transformer_engine_jupiter.sh` installs Transformer Engine into an existing
environment instead, by building the extension there.
