# Dataset

This project uses **NASA C-MAPSS** (Commercial Modular Aero-Propulsion System Simulation),
subset **FD001**: simulated run-to-failure data for turbofan engines
(100 training engines, 100 test engines, 1 operating condition, 1 fault mode).

The raw files are **not committed** to this repository. Download them from one of:

1. NASA Prognostics Center of Excellence data repository:
   https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
2. Direct ZIP: https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip
3. Zenodo mirror: https://zenodo.org/records/15346912

Files needed for FD001: `train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`.
Place them in this folder if you want to re-run the notebook locally.

**Citation:** A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation Data Set",
NASA Prognostics Data Repository, NASA Ames Research Center.
