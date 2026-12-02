# SMARTIES package

**SMARTIES**: Spin MAp Reduction Toolkit for systematics Impact EStimation. 

**SMARTIES** is the extension of the map-based approach described in [McCallum et al. (2022)](https://academic.oup.com/mnras/article/513/3/3610/6541854) to simulate systematics at the map-level. 

Tutorial cases are coming in the near future.

## Documentation

The documentation (user guide, examples and API reference) is available at [https://smarties.readthedocs.io/en/latest/](https://smarties.readthedocs.io/en/latest/). 

For LiteBIRD, the production of the $h$-maps with litebird_sim is documented at [https://litebird-sim.readthedocs.io/en/latest/h_maps.html](https://litebird-sim.readthedocs.io/en/latest/h_maps.html), and the notebook [litebird_sim_smarties.ipynb](https://github.com/litebird/litebird_sim/blob/master/notebooks/litebird_sim_smarties.ipynb) runs SMARTIES on them.

The files live in [`docs/`](docs/) and can be locally built with [Zensical](https://zensical.org):

```bash
pip install --group docs   # pip >= 25.1
zensical serve             # live preview at http://localhost:8000
```

## Installation

The easiest way to install `smarties` is from [PyPI](https://pypi.org/project/smartiespy/) (Python ≥ 3.13):

```bash
pip install smartiespy
```

> [!IMPORTANT]
> The distribution is named `smartiespy`, and imported with `import smarties`. `pip install smarties` installs an unrelated package.

To use the example $h$-maps of `tests/data` (stored with [Git LFS](https://git-lfs.com)) or to develop `smarties`, install it from the repository:

- clone the repo
    ```
    git clone https://github.com/simonsobs/smarties.git && cd smarties
    ```

- install `smarties`
    ```bash
    pip install .
    ```
    or, for development,
    ```bash
    pip install -e .
    ```

- or, with [uv](https://docs.astral.sh/uv/), create a virtual environment from the pinned
  versions of `uv.lock`
    ```bash
    uv sync 
    ```

## License
This code is released under the MIT license, which can be found in the [LICENSE](LICENSE) file.


## Citation
If you use `smarties`, please consider citing:
```
@unpublished{Morshed:2026,
    author = "The Simons Observatory Collaboration",
    title = "{The Simons Observatory: A framework for efficient map-based simulations of instrumental systematics for CMB surveys}",
    note = {In prep.}
}
@article{Demay:2026efp,
    author = "Demay, Camille and Morshed, Magdy and Gerbino, Martina and Pagano, Luca",
    title = "{Exact map-space beam convolution via spin-mapmaking}",
    eprint = "2610.20231",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    month = "10",
    year = "2026"
}

```
