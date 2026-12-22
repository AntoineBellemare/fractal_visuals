"""Control of multifractality in diffusion models.

Regressors that read c1 and c2 from pixels or SDXL latents, classifier guidance
built on them, the scaffold and ControlNet conditioning paths, and the corpus
labelling utilities. These modules need the ``diffusion`` extra
(``pip install -e ".[diffusion]"``) and are imported on demand, so
``import fractalism`` stays light.

Each module with a command line runs as ``python -m fractalism.control.<name>``.
"""
