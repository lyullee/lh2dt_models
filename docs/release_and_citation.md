# Release, DOI, and PyPI Guide

## Identifiers

- Repository/project: `lh2dt_models`
- Python distribution: `lh2dt_models`
- Python implementation import: `lh2dt`
- Initial version: `0.1.0`

## Local release checks

```bash
python -m pip install -e ".[dev]"
pytest -q
python -m build
python -m twine check dist/*
```

## GitHub

Create `lyullee/lh2dt_models` and push the `main` branch. Do not add field
historian data, photographs, videos, P&IDs, site tags, or private asset catalogs.

## DOI through Zenodo

GitHub releases are archived automatically for the repository enabled in
Zenodo. Use the DOI for the version cited. Version 0.2.1 is archived at
[10.5281/zenodo.24864771](https://doi.org/10.5281/zenodo.24864771). The
[project DOI](https://doi.org/10.5281/zenodo.23206688) refers to the
collection of versions.

After each release is archived, update the version, release date, and
version DOI in [CITATION.cff](../CITATION.cff) and the citation in the
[README](../README.md#release-doi-and-citation).

## PyPI

Confirm that the distribution name is available and configure a PyPI API token or
Trusted Publisher. A local upload is:

```bash
python -m twine upload dist/*
```

The token must never be committed to Git or pasted into chat. The included GitHub
Actions workflow can publish on a release after PyPI Trusted Publisher is configured.
