from setuptools import find_packages, setup

setup(
    name='rmda-net',
    version='1.0.0',
    description='RMDA-Net: single-stage damage assessment for multi-class road markings',
    packages=find_packages(include=['mmseg', 'mmseg.*']),
    python_requires='>=3.8',
)
