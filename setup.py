from setuptools import setup

setup(
    name="litlm",
    version="0.6.0",
    description="Agent-friendly LiteLLM wrapper with async, parallel, resumable batches",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    author="Damien Sileo",
    url="https://github.com/sileod/litlm",
    py_modules=["litlm", "litlm_providers", "litlm_cli", "litlm_decisions", "litlm_health", "litlm_harness"],
    install_requires=[
        # Compromised releases (1.82.7/1.82.8: TeamPCP; 1.107.0: Oct 2026 malicious fork publish).
        "litellm!=1.82.7,!=1.82.8,!=1.107.0",
        "httpx",
        "tqdm",          # Required for progress bars
        "requests",      # Required for fetching OpenRouter models
        "appdirs",       # Required for cross-platform cache paths
        "nest_asyncio",  # Required for Jupyter/Loop patching
    ],
    entry_points={"console_scripts": ["litlm=litlm_cli:main"]},
    classifiers=[
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.6",
)
