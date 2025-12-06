# Modeling Vector-Based Navigation and Neural Plasticity
## From Grid Cell Emergence to Functional Recovery

**Authors**: Xiaowen Guo*, Jiajun Ma*, Zijie Zhang* (*Equal contribution)

## Overview

This project investigates the emergence of grid cells in Recurrent Neural Networks (RNNs) trained on path integration tasks and explores the network's plasticity through lesion and recovery experiments.

We replicate the seminal work of [Banino et al. (2018)](https://www.nature.com/articles/s41586-018-0102-6), demonstrating that hexagonal grid-like representations spontaneously emerge in RNNs trained to perform vector-based navigation. Building upon this, we conduct novel experiments to simulate neural damage (lesions) and observe the network's ability to recover function through plasticity.

## Key Findings

1.  **Replication**: Successfully reproduced the spontaneous emergence of hexagonal grid-like firing patterns in RNN hidden units trained on path integration.
2.  **Lesion Impact**: Ablating 50% of the top grid cells resulted in a 24-fold increase in navigation error. However, performance degradation saturated at higher lesion levels, supporting a distributed population coding hypothesis.
3.  **Functional Recovery**: Continued training of the lesioned network led to rapid and near-complete (99.9%) recovery of path integration performance.
4.  **Neural Recruitment**: Recovery was driven by the "recruitment" of previously silent or non-spatial neurons (approx. 623 units), which developed new grid-like tuning curves to compensate for the lost units.

## Repository Structure

- `main.ipynb`: The main notebook containing the complete workflow: model loading, evaluation, visualization of ratemaps/grid scores, and the lesion/recovery experiments.
- `model.py`: Definition of the RNN architecture.
- `place_cells.py`: Simulation of hippocampal place cells used as supervision targets.
- `trajectory_generator.py`: Generation of simulated trajectories and velocity inputs.
- `trainer.py`: Training loop and evaluation utilities.
- `scores.py`: Functions for calculating grid scores and spatial autocorrelation.
- `visualize.py`: Visualization tools for ratemaps and trajectories.
- `utils.py`: General utility functions.
- `models/`: Directory containing pre-trained model weights.

## Getting Started

### Prerequisites

The project requires Python and standard deep learning libraries. Install dependencies using:

```bash
conda create -n gridcell python=3.13
conda activate gridcell
pip install -r requirements.txt
```

### Usage

The core analysis and experiments are encapsulated in the Jupyter Notebook `main.ipynb`.

1.  **Launch Jupyter Notebook**:
    ```bash
    jupyter notebook main.ipynb
    ```

2.  **Run the Notebook**:
    - **Part I** covers the replication of Banino et al. (2018), visualizing the pre-trained model's performance and emergent grid cells.
    - **Part II** performs the lesion and recovery experiments.

    *Note: By default, the notebook loads a pre-trained model. To train from scratch, modify the configuration in Section 3.1 as instructed in the notebook.*

## References

- Banino, A., Barry, C., Uria, B., et al. "Vector-based navigation using grid-like representations in artificial agents." *Nature*, 557, 429–433, 2018.
- Cueva, C. J., & Wei, X. X. "Emergence of grid-like representations by training recurrent neural networks to perform path integration." *ICLR*, 2018.
- Bonnevie, T., et al. "Grid cells require excitatory drive from the hippocampus." *Nature Neuroscience*, 16(3), 309–317, 2013.
- Fyhn, M., et al. "Hippocampal remapping and grid realignment in entorhinal cortex." *Nature*, 446, 190–194, 2007.
- McNaughton, B. L., et al. "Path integration and the neural basis of the 'cognitive map'." *Nature Rev. Neurosci.*, 7(8), 663–678, 2006.
- Van Cauter, T., et al. "Distinct roles of medial and lateral entorhinal cortex in spatial cognition." *Cerebral Cortex*, 23(2), 451–459, 2013.

## Acknowledgements

This codebase builds upon the [grid-pattern-formation](https://github.com/ganguli-lab/grid-pattern-formation) extension. We sincerely thank the original authors for making their work publicly available.