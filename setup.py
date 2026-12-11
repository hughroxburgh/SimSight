from setuptools import find_packages, setup

NAME = 'SimSight'
DESCRIPTION = 'Ray tracing line-of-sight observables (DM, RM, SZ, ...) through cosmological simulations'
URL = 'https://github.com/hughroxburgh/SimSight'
EMAIL = 'roxburghhugh@gmail.com'
AUTHOR = 'Hugh Roxburgh'
VERSION = '0.1.0'

# -- Needed for everything -- #
REQUIRED = ['numpy',
            'scipy',
            'numba',
            'astropy',
            'matplotlib',
            'joblib',
            'tqdm',
            'imageio',
            'psutil',
            'h5py']

# -- Only needed for one simulation suite, or one feature (pip install "SimSight[tng]" etc.) -- #
EXTRAS = {'tng':     ['illustris_python @ git+https://github.com/illustristng/illustris_python.git'],
          'simba':   ['caesar', 'Pylians', 'yt'],
          'fullsky': ['healpy']}

with open('README.md') as f:
    LONG_DESCRIPTION = f.read()

setup(
    name=NAME,
    version=VERSION,
    description=DESCRIPTION,
    long_description=LONG_DESCRIPTION,
    long_description_content_type='text/markdown',
    url=URL,
    author=AUTHOR,
    author_email=EMAIL,
    license='MIT',
    packages=find_packages(),
    python_requires='>=3.9',
    install_requires=REQUIRED,
    extras_require=EXTRAS,
)
