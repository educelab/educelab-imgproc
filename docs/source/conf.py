# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import sys
from pathlib import Path
from importlib import metadata
from datetime import datetime as dt, timezone as tz

module_path = Path('../../src/').resolve()
sys.path.insert(0, str(module_path))


project = 'educelab-imgproc'
copyright = f'{dt.now(tz.utc).year} EduceLab, University of Kentucky'
author = 'EduceLab'
release = metadata.version('educelab-imgproc')
version = '.'.join(release.split('.')[:2])


# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    'sphinx.ext.autodoc',
    'sphinx_rtd_theme'
]

autodoc_type_aliases = {
    'CommandStrList': 'CommandStrList',
    'Command': 'Command',
    'CommandList': 'CommandList',
    'Pipeline': 'Pipeline'
}

templates_path = ['_templates']
exclude_patterns = []


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_theme = 'sphinx_rtd_theme'
html_static_path = ['_static']
