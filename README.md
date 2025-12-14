# ML Example Notebooks

Small, self-contained notebooks that explore core machine-learning concepts (capacity, optimization choices, and simple statistics). They were relocated from `pioneerML/deprecated/notebooks` and organized by theme.

## Structure
- `hyperparameters/architecture/`: activation functions, attention heads, model depth/width.
- `hyperparameters/optimization/`: batch size, learning rate, optimizer choice.
- `hyperparameters/regularization/`: dropout, ridge strength, weight decay.
- `fundamentals/`: line fitting, polynomial overfitting, smoothing windows.
- `statistics/`: histogram bin width heuristics.

## Quickstart
1. From this folder, create an environment: `python -m venv .venv && source .venv/bin/activate`.
2. Install the basics (adjust as needed per notebook): `pip install jupyter matplotlib numpy pandas scikit-learn`.
3. Launch and browse: `jupyter lab` (or `jupyter notebook`).

## Notebook Guide
- `hyperparameters/architecture/activation_functions_local_vs_global.ipynb`: compares how activation functions behave when tuned locally vs globally.
- `hyperparameters/architecture/attention_heads_local_vs_global.ipynb`: explores attention head counts and their impact.
- `hyperparameters/architecture/model_depth_local_vs_global.ipynb` and `model_width_local_vs_global.ipynb`: effect of depth/width changes.
- `hyperparameters/optimization/batch_size_local_vs_global.ipynb`: batch-size sweeps and stability.
- `hyperparameters/optimization/learning_rate_local_vs_global.ipynb`: learning-rate selection strategies.
- `hyperparameters/optimization/optimizer_choice_local_vs_global.ipynb`: optimizer comparisons.
- `hyperparameters/regularization/dropout_local_vs_global.ipynb`: dropout rates and performance.
- `hyperparameters/regularization/regularization_strength_ridge.ipynb`: ridge penalty strengths.
- `hyperparameters/regularization/weight_decay_local_vs_global.ipynb`: weight decay as a regularizer.
- `fundamentals/simple_line_fit_two_choices.ipynb`: fitting a line with two candidate models.
- `fundamentals/polynomial_degree_overfitting.ipynb`: over/underfitting via polynomial degree.
- `fundamentals/smoothing_window_effect.ipynb`: smoothing windows on noisy signals.
- `statistics/histogram_bin_width.ipynb` and `histogram_bin_width_simple.ipynb`: how bin width choices shape histograms.
