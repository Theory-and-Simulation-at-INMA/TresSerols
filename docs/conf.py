"""Sphinx configuration of the TresSerols documentation.

Build from the repository root (Doxygen must be installed for the C and C++
API pages, and LaTeX with dvisvgm for the formulas):

    uv run --group docs sphinx-build docs docs/_build/html

The Python API is read from the installed package (autodoc); the C and C++
API from the public headers, through Doxygen's XML (run here) and breathe.
"""

import os
import re
import shutil
import subprocess
import sys

import tres_serols

HERE = os.path.dirname(os.path.abspath(__file__))

# -- project ---------------------------------------------------------------

project = "TresSerols"
author = "\n".join(("Jesús Carrete Montaña", "Martí Raya-Moreno"))
copyright = "\n".join(
    (
        "2026, Jesús Carrete Montaña <jcarrete@unizar.es>",
        "2026, Martí Raya-Moreno <martirm@physik.hu-berlin.de>",
    )
)
release = tres_serols.__version__
version = ".".join(release.split(".")[:2])

# -- general -----------------------------------------------------------------

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.imgmath",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "breathe",
    "sphinx_gallery.gen_gallery",
]

# The gallery: the scripts examples/plot_*.py, run at build time (their
# figures and output go into the pages); the subdirectories hold data and
# the Fortran example, not gallery scripts.
sphinx_gallery_conf = {
    "examples_dirs": os.path.join("..", "examples"),
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/plot_",
    "ignore_pattern": r"__init__\.py",
    "within_subsection_order": "FileNameSortKey",
    "download_all_examples": False,
    "remove_config_comments": True,
    "matplotlib_animations": False,
}
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build", "Doxyfile"]
templates_path = []

myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3

# Math as SVG images, rendered at build time by LaTeX and dvisvgm (both
# needed to build the documentation); custom.css inverts them in dark mode.
imgmath_image_format = "svg"
imgmath_use_preview = True  # baseline alignment of inline math
imgmath_font_size = 14
imgmath_latex_preamble = r"""
\usepackage{amsmath,amssymb,bm,dsfont}
\newcommand{\one}{\mathds{1}}
\newcommand{\Tr}{\operatorname{Tr}}
\newcommand{\PV}{\operatorname{P.V.}}
\newcommand{\sgn}{\operatorname{sgn}}
\newcommand{\diag}{\operatorname{diag}}
\newcommand{\re}{\operatorname{Re}}
\newcommand{\im}{\operatorname{Im}}
"""

# numpy-style docstrings, types in the description
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_rtype = False
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}
autosummary_generate = False

# every doxygenfile directive re-declares namespace tres_serols
suppress_warnings = ["duplicate_declaration.cpp"]


MATH_ROLE = re.compile(r"(:math:`[^`]*`)")


def escape_bars(app, what, name, obj, options, lines):
    """Bars in docstring prose (e.g. "int | None") would read as
    reStructuredText substitutions; the docstrings use no tables, so escape
    every bar outside math (:math:`...` and the bodies of .. math::)."""
    in_math, indent = False, 0
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if in_math:
            if stripped and len(line) - len(stripped) <= indent:
                in_math = False
            else:
                continue
        if stripped.startswith(".. math::"):
            in_math, indent = True, len(line) - len(stripped)
            continue
        parts = MATH_ROLE.split(line)
        lines[i] = "".join(
            p if k % 2 else p.replace("|", r"\|") for k, p in enumerate(parts)
        )


def setup(app):
    # before napoleon (priority 500), which then sees the escaped text
    app.connect("autodoc-process-docstring", escape_bars, priority=400)


intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True

# -- C and C++ API: Doxygen XML, read by breathe ------------------------------

DOXYGEN_XML = os.path.join(HERE, "_build", "doxygen", "xml")
if shutil.which("doxygen"):
    os.makedirs(os.path.dirname(DOXYGEN_XML), exist_ok=True)
    subprocess.run(["doxygen", "Doxyfile"], cwd=HERE, check=True)
elif not os.path.isdir(DOXYGEN_XML):
    sys.stderr.write(
        "doxygen not found: the C and C++ API pages will be empty\n"
    )
breathe_projects = {"libtres_serols": DOXYGEN_XML}
breathe_default_project = "libtres_serols"
breathe_default_members = ("members",)
breathe_domain_by_extension = {"h": "c", "hpp": "cpp"}

# -- HTML ------------------------------------------------------------------

html_theme = "furo"
html_title = f"TresSerols {release}"
html_static_path = ["_static"]
# The Source family: Source Sans 3 for the text, Source Serif 4 for the
# headings, Source Code Pro for code (Furo's font stacks below)
html_css_files = [
    "https://fonts.googleapis.com/css2?family=Source+Code+Pro:ital,wght@"
    "0,400;0,600;1,400&family=Source+Sans+3:ital,wght@0,400;0,600;0,700;"
    "1,400&family=Source+Serif+4:wght@600;700&display=swap",
    "custom.css",
]
html_favicon = "_static/favicon.svg"
html_show_sourcelink = False
# the published site, for the pages' canonical addresses
html_baseurl = "https://theory-and-simulation-at-inma.github.io/TresSerols/"
pygments_style = "friendly"
pygments_dark_style = "monokai"

# Cerulean for structure and links (the logo's blue), slate neutrals tinted
# toward it, and broom yellow (the logo's yellow) for rules and highlights
# only: broom is too light for text on white.
html_theme_options = {
    "light_css_variables": {
        "font-stack": '"Source Sans 3", -apple-system, BlinkMacSystemFont, '
        '"Segoe UI", Helvetica, Arial, sans-serif',
        "font-stack--monospace": '"Source Code Pro", SFMono-Regular, Menlo, '
        "Consolas, monospace",
        "font-stack--headings": '"Source Serif 4", Georgia, serif',
        "color-brand-primary": "#055473",
        "color-brand-content": "#00678d",
        "color-brand-visited": "#0a445d",
        "color-accent": "#c88c12",
        "color-foreground-primary": "#151e25",
        "color-foreground-secondary": "#4b5965",
        "color-background-primary": "#ffffff",
        "color-background-secondary": "#f5f8fa",
        "color-highlight-on-target": "#fbf1d9",
        "color-admonition-title--note": "#00678d",
        "color-admonition-title-background--note": "#eef7fb",
        "color-sidebar-background": "#f3f7fa",
        "color-sidebar-item-background--hover": "#d5ecf5",
        "color-inline-code-background": "#e8eef2",
    },
    "dark_css_variables": {
        "color-brand-primary": "#6dbbdc",
        "color-brand-content": "#a8d6ea",
        "color-brand-visited": "#8cc6e0",
        "color-accent": "#e3a92f",
        "color-foreground-primary": "#e8eef2",
        "color-foreground-secondary": "#b3c0ca",
        "color-background-primary": "#151e25",
        "color-background-secondary": "#10181e",
        "color-highlight-on-target": "#3a2c0c",
        "color-admonition-title--note": "#6dbbdc",
        "color-admonition-title-background--note": "#0d2a38",
        "color-sidebar-background": "#10181e",
        "color-sidebar-item-background--hover": "#1a2a35",
        "color-inline-code-background": "#1c2831",
    },
    "light_logo": "logo.svg",
    "dark_logo": "logo.svg",
    "sidebar_hide_name": False,
    "navigation_with_keys": True,
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/Theory-and-Simulation-at-INMA/TresSerols",
            "html": '<svg stroke="currentColor" fill="currentColor" '
            'stroke-width="0" viewBox="0 0 16 16"><path fill-rule="evenodd" '
            'd="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17'
            ".55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23"
            "-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82"
            ".72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89"
            "-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67"
            "-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2"
            "-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07"
            "-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0"
            ' .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"></path>'
            "</svg>",
            "class": "",
        },
    ],
}
