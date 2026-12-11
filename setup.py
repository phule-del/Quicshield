from setuptools import setup, find_packages

setup(
    name="quicshield-ai",
    version="1.0.0",
    description="Encrypted QUIC/HTTP-3 Traffic Fingerprinting for Intelligent Security Monitoring",
    author="Parth, Nishant Sarathe, Vreha Jadhav",
    author_email="quicshield@nmims.edu",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.10",
    install_requires=[
        line.strip()
        for line in open("requirements.txt")
        if line.strip() and not line.startswith("#")
    ],
    entry_points={
        "console_scripts": [
            "quicshield=cli:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
)
