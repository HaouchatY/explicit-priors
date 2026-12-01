# Explicit Priors

[![GitHub](https://img.shields.io/badge/GitHub-Repo-black?logo=github)](https://github.com/HaouchatY/explicit-priors)
[![Docs](https://img.shields.io/badge/Docs-GitHub%20Pages-blue?logo=github)](https://HaouchatY.github.io/explicit-priors/)

Explicit Priors fits fields-of-experts image priors in closed form: one linear solve, no training loop.

<p align="center"><img src="doc/potentials.png" width="720" alt="3x3 DCT filters and their MAP potentials"></p>
<p align="center"><sub>3×3 DCT filters and their MAP potentials, noise 0.1, 400 BSD images:
<code>python doc/make_figures.py --data path/to/BSD</code></sub></p>

## Setup

```bash
# user install
pip install explicit_priors@git+https://github.com/HaouchatY/explicit-priors.git

# developer install
git clone https://github.com/HaouchatY/explicit-priors.git
cd explicit-priors/
pip install -e ".[dev,examples]"
pre-commit install

# run test suite
pytest src/explicit_priors_tests
```

## Usage

```python
import explicit_priors as ep

prior = ep.fit(ep.filters.dct(7), images, sigma=0.1, objective="map")  # or ep.pretrained("map_0.1")
prior = ep.fit_local(images, sigma=25 / 255)  # 482 explicit filters + local energy, or ep.pretrained("mmse_482")
x = ep.denoise(prior, y)
```
