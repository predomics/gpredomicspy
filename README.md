# gpredomicspy

Python bindings for the [gpredomics](https://github.com/predomics/gpredomics) Rust engine.

**gpredomics** discovers sparse, interpretable predictive models using BTR (Binary/Ternary/Ratio) languages. Designed for omics/metagenomics data but applicable to any binary classification task.

## Requirements

- Python >= 3.8
- Rust toolchain (for building from source)
- numpy, pandas

## Installation

```bash
# From source (requires Rust toolchain)
pip install .

# Or using maturin for development
pip install maturin
maturin develop
```

## Quick Start

```python
from gpredomicspy import Param, fit

# Load parameters
param = Param()
param.load("param.yaml")
param.set("max_epochs", 50)
param.set("population_size", 5000)

# Run
experiment = fit(param)

# Results
best = experiment.best_population().best()
metrics = best.get_metrics()
print(f"AUC: {metrics['auc']:.4f}")
print(f"Features: {best.get_features()}")
```

## Multiclass

With `general.task: multiclass` the K-class problem is split into binary problems
(one-vs-one or one-vs-all) and the best model of each is combined into one classifier.

```python
from gpredomicspy import Param, fit_multiclass

param = Param()
param.load("param.yaml")                        # general.task: multiclass, data.classes: [...]
param.set_string("multiclass_strategy", "ovo")  # or "ova"
param.set_string("multiclass_aggregation", "vote_tie_break")  # or "vote", "maximization"

exp = fit_multiclass(param)
print(exp.classes(), exp.test_metrics()["macro_f1"])
for sub in exp.submodels():
    print(sub["positive_label"], "vs", sub["negative_label"] or "rest", sub["individual"])
predicted = exp.predict_test()                  # class codes, in the order of exp.classes()
```

The label file holds one class name per sample. With `general.cv`, the whole procedure is
cross-validated (`exp.cv()`); `multiclass_sharing` (`unconstrained`, `semi_constrained`,
`fully_constrained`) sets how far the sub-models must use the same variables.

## Development Status

This package is in early development (Phase 1: Core Bindings).

## License

GPL-3.0 - see [gpredomics](https://github.com/predomics/gpredomics) for details.
