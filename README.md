# Machine Learning-Based Environmental Alert Prioritization

## Project Overview

This research project investigates how machine learning-based data prioritization can improve the delivery of critical environmental alerts in remote sensor networks with limited connectivity.

The project uses synthetic environmental sensor data, a Random Forest classifier, and a discrete-event network simulation to compare three packet scheduling methods:

- First-In, First-Out (FIFO)
- Optimized rule-based prioritization
- Machine learning-based prioritization

## Experimental Design

The simulation evaluates four network scenarios:

- Normal
- Congested
- Unreliable
- Severe

Each scheduling method is evaluated 30 times under each network scenario, resulting in 360 simulations and 648,000 simulated packet instances.

## Key Results

- Random Forest classification accuracy: 88.82%
- Optimized rule-based classification accuracy: 78.35%
- Critical on-time delivery under congestion:
  - FIFO: 1.72%
  - Rule-based: 72.86%
  - Machine learning: 82.83%
- Machine learning reduced average critical delivery latency under congestion by 93.51% compared with FIFO and 48.93% compared with optimized rule-based scheduling.

## Technologies

- Python
- NumPy
- Pandas
- Scikit-learn
- SimPy
- SciPy
- Matplotlib

## Installation

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Experiments

Validate the simulation:

```bash
python src/validate_simulation.py
```

Execute all experimental simulations:

```bash
python src/run_experiments.py
```

Perform statistical analysis:

```bash
python src/analyze_results.py
```

Generate research figures:

```bash
python src/generate_graphs.py
```

## Project Structure

- `data/` — Synthetic environmental datasets and classifier predictions
- `models/` — Trained Random Forest model and optimized rule-based thresholds
- `src/` — Data generation, classification, simulation, and analysis scripts
- `results/` — Experimental results, statistical analysis, and research figures

## Research Limitations

The experiments use synthetic environmental data and simulated network conditions. The findings demonstrate performance within the experimental environment and have not been validated using physical environmental sensor networks.

## Author

Aleksen Thayer, Kaharra Wilcoxon

Oregon Institute of Technology