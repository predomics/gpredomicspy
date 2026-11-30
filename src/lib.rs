use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use flexi_logger::{Logger, WriteMode};

use gpredomics::data::Data as GData;
use gpredomics::experiment::{Experiment as GExperiment, ExperimentMetadata};
use gpredomics::individual::Individual as GIndividual;
use gpredomics::multiclass::{
    MulticlassExperiment as GMulticlassExperiment, MulticlassMetrics as GMulticlassMetrics,
};
use gpredomics::param::Param as GParam;
use gpredomics::population::Population as GPopulation;

// ---------------------------------------------------------------------------
// Helpers: convert u8 language/data_type codes to human-readable strings
// ---------------------------------------------------------------------------

fn language_name(lang: u8) -> &'static str {
    match lang {
        0 => "binary",
        1 => "ternary",
        2 => "pow2",
        3 => "ratio",
        4 => "binary-or",
        5 => "ternary-or",
        6 => "pow2-or",
        7 => "ratio-or",
        101 => "mcmc_generic",
        _ => "unknown",
    }
}

fn data_type_name(dt: u8) -> &'static str {
    match dt {
        0 => "raw",
        1 => "prevalence",
        2 => "log",
        3 => "zscore",
        _ => "unknown",
    }
}

// ---------------------------------------------------------------------------
// Param wrapper
// ---------------------------------------------------------------------------

/// Parameter configuration for gpredomics algorithms.
///
/// Load from a YAML file or create with defaults, then modify individual
/// parameters before passing to `fit()`.
#[pyclass]
#[derive(Clone)]
struct Param {
    inner: GParam,
}

#[pymethods]
impl Param {
    /// Create a new Param with default values.
    #[new]
    fn new() -> Self {
        Param {
            inner: GParam::default(),
        }
    }

    /// Load parameters from a YAML configuration file.
    ///
    /// Args:
    ///     path: Path to the YAML parameter file.
    fn load(&mut self, path: &str) -> PyResult<()> {
        self.inner = gpredomics::param::get(path.to_string())
            .map_err(|e| PyValueError::new_err(format!("Failed to load params: {}", e)))?;
        Ok(())
    }

    /// Set a numeric parameter by name.
    ///
    /// Args:
    ///     name: Parameter name (e.g., "max_epochs", "population_size").
    ///     value: Numeric value to set.
    fn set(&mut self, name: &str, value: f64) -> PyResult<()> {
        match name {
            // General
            "seed" => self.inner.general.seed = value as u64,
            "thread_number" => self.inner.general.thread_number = value as usize,
            "k_penalty" => self.inner.general.k_penalty = value,
            "fr_penalty" => self.inner.general.fr_penalty = value,
            "bias_penalty" => self.inner.general.bias_penalty = value,
            "epsilon" | "data_type_epsilon" => self.inner.general.data_type_epsilon = value,
            "n_model_to_display" => self.inner.general.n_model_to_display = value as u32,

            // GA
            "population_size" => self.inner.ga.population_size = value as u32,
            "max_epochs" => self.inner.ga.max_epochs = value as usize,
            "min_epochs" => self.inner.ga.min_epochs = value as usize,
            "max_age_best_model" => self.inner.ga.max_age_best_model = value as usize,
            "k_min" | "ga_kmin" => self.inner.ga.k_min = value as usize,
            "k_max" | "ga_kmax" => self.inner.ga.k_max = value as usize,
            "select_elite_pct" => self.inner.ga.select_elite_pct = value,
            "select_niche_pct" => self.inner.ga.select_niche_pct = value,
            "select_random_pct" => self.inner.ga.select_random_pct = value,
            "mutated_children_pct" => self.inner.ga.mutated_children_pct = value,

            // Beam
            "best_models_criterion" => self.inner.beam.best_models_criterion = value,
            "max_nb_of_models" => self.inner.beam.max_nb_of_models = value as usize,
            "max_clause_size" => self.inner.beam.max_clause_size = value as usize,

            // CV
            "outer_folds" => self.inner.cv.outer_folds = value as usize,
            "inner_folds" => self.inner.cv.inner_folds = value as usize,
            "overfit_penalty" => self.inner.cv.overfit_penalty = value,
            "cv_best_models_ci_alpha" => self.inner.cv.cv_best_models_ci_alpha = value,

            // MCMC
            "n_iter" => self.inner.mcmc.n_iter = value as usize,
            "n_burn" => self.inner.mcmc.n_burn = value as usize,
            "lambda" | "mcmc_lambda" => self.inner.mcmc.lambda = value,
            "nmin" => self.inner.mcmc.nmin = value as u32,
            "p0" | "mcmc_p0" => self.inner.mcmc.p0 = value,
            "n_chains" => self.inner.mcmc.n_chains = value as usize,

            // ACO
            "n_ants" => self.inner.aco.n_ants = value as usize,
            "aco_max_iterations" => self.inner.aco.max_iterations = value as usize,
            "aco_min_iterations" => self.inner.aco.min_iterations = value as usize,
            "alpha" => self.inner.aco.alpha = value,
            "beta" => self.inner.aco.beta = value,
            "rho" => self.inner.aco.rho = value,
            "tau_min" => self.inner.aco.tau_min = value,
            "tau_max" => self.inner.aco.tau_max = value,
            "elite_weight" => self.inner.aco.elite_weight = value,
            "aco_k_min" => self.inner.aco.k_min = value as usize,
            "aco_k_max" => self.inner.aco.k_max = value as usize,

            // SA
            "initial_temperature" => self.inner.sa.initial_temperature = value,
            "cooling_rate" => self.inner.sa.cooling_rate = value,
            "min_temperature" => self.inner.sa.min_temperature = value,
            "sa_max_iterations" => self.inner.sa.max_iterations = value as usize,
            "sa_k_min" => self.inner.sa.k_min = value as usize,
            "sa_k_max" => self.inner.sa.k_max = value as usize,

            // ILS
            "ils_max_iterations" => self.inner.ils.max_iterations = value as usize,
            "perturbation_size" => self.inner.ils.perturbation_size = value as usize,
            "local_search_steps" => self.inner.ils.local_search_steps = value as usize,
            "max_no_improve" => self.inner.ils.max_no_improve = value as usize,
            "ils_k_min" => self.inner.ils.k_min = value as usize,
            "ils_k_max" => self.inner.ils.k_max = value as usize,

            // LASSO
            "alpha_min" => self.inner.lasso.alpha_min = value,
            "alpha_max" => self.inner.lasso.alpha_max = value,
            "n_alphas" => self.inner.lasso.n_alphas = value as usize,
            "l1_ratio" => self.inner.lasso.l1_ratio = value,

            // Beam
            "k_start" | "beam_kmin" => self.inner.beam.k_start = value as usize,
            "k_stop" | "beam_kmax" => self.inner.beam.k_stop = value as usize,

            // Importance
            "n_permutations_mda" => self.inner.importance.n_permutations_mda = value as usize,

            // Voting
            "min_perf" => self.inner.voting.min_perf = value,
            "min_diversity" => self.inner.voting.min_diversity = value,
            "fbm_ci_alpha" => self.inner.voting.fbm_ci_alpha = value,
            "method_threshold" => self.inner.voting.method_threshold = value,

            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown numeric parameter: {}",
                    name
                )))
            }
        }
        Ok(())
    }

    /// Set a string parameter by name.
    ///
    /// Args:
    ///     name: Parameter name (e.g., "algo", "language", "fit").
    ///     value: String value to set.
    fn set_string(&mut self, name: &str, value: &str) -> PyResult<()> {
        match name {
            "algo" => self.inner.general.algo = value.to_string(),
            "language" => self.inner.general.language = value.to_string(),
            "data_type" => self.inner.general.data_type = value.to_string(),
            "fit" => {
                self.inner.general.fit = serde_yaml::from_str(value)
                    .map_err(|e| PyValueError::new_err(format!("Invalid fit function: {}", e)))?
            }
            "log_level" => self.inner.general.log_level = value.to_string(),
            "feature_selection_method" => {
                self.inner.data.feature_selection_method =
                    serde_yaml::from_str(value).map_err(|e| {
                        PyValueError::new_err(format!("Invalid feature_selection_method: {}", e))
                    })?
            }
            "fbm_ci_method" => {
                self.inner.voting.fbm_ci_method = serde_yaml::from_str(value)
                    .map_err(|e| PyValueError::new_err(format!("Invalid fbm_ci_method: {}", e)))?
            }
            "cv_fbm_ci_method" => {
                self.inner.cv.cv_fbm_ci_method = serde_yaml::from_str(value).map_err(|e| {
                    PyValueError::new_err(format!("Invalid cv_fbm_ci_method: {}", e))
                })?
            }
            "voting_method" => {
                self.inner.voting.method = serde_yaml::from_str(value)
                    .map_err(|e| PyValueError::new_err(format!("Invalid voting_method: {}", e)))?
            }
            "task" => {
                self.inner.general.task = Some(
                    serde_yaml::from_str(value)
                        .map_err(|e| PyValueError::new_err(format!("Invalid task: {}", e)))?,
                )
            }
            "multiclass_strategy" => {
                self.inner.multiclass.strategy = serde_yaml::from_str(value).map_err(|e| {
                    PyValueError::new_err(format!("Invalid multiclass_strategy: {}", e))
                })?
            }
            "multiclass_sharing" => {
                self.inner.multiclass.sharing = serde_yaml::from_str(value).map_err(|e| {
                    PyValueError::new_err(format!("Invalid multiclass_sharing: {}", e))
                })?
            }
            "multiclass_aggregation" => {
                self.inner.multiclass.aggregation = serde_yaml::from_str(value).map_err(|e| {
                    PyValueError::new_err(format!("Invalid multiclass_aggregation: {}", e))
                })?
            }
            "mcmc_method" => self.inner.mcmc.method = value.to_string(),
            "beam_method" => {
                self.inner.beam.method = serde_yaml::from_str(value)
                    .map_err(|e| PyValueError::new_err(format!("Invalid beam_method: {}", e)))?
            }
            "importance_aggregation" => {
                self.inner.importance.importance_aggregation =
                    serde_yaml::from_str(value).map_err(|e| {
                        PyValueError::new_err(format!("Invalid importance_aggregation: {}", e))
                    })?
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown string parameter: {}",
                    name
                )))
            }
        }
        Ok(())
    }

    /// Set a boolean parameter by name.
    fn set_bool(&mut self, name: &str, value: bool) -> PyResult<()> {
        match name {
            "gpu" => self.inner.general.gpu = value,
            "cv" => self.inner.general.cv = value,
            "keep_trace" => self.inner.general.keep_trace = value,
            "features_in_rows" => self.inner.data.features_in_rows = value,
            "inverse_classes" => self.inner.data.inverse_classes = value,
            "vote" => self.inner.voting.vote = value,
            "compute_importance" => self.inner.importance.compute_importance = value,
            "scaled_importance" => self.inner.importance.scaled_importance = value,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown boolean parameter: {}",
                    name
                )))
            }
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        format!(
            "Param(algo={}, language={}, data_type={})",
            self.inner.general.algo, self.inner.general.language, self.inner.general.data_type
        )
    }
}

// ---------------------------------------------------------------------------
// Individual wrapper
// ---------------------------------------------------------------------------

/// A single predictive model discovered by gpredomics.
///
/// Contains the model's features, coefficients, and performance metrics.
#[pyclass]
#[derive(Clone)]
struct Individual {
    inner: GIndividual,
}

#[pymethods]
impl Individual {
    /// Get the model's performance metrics as a dictionary.
    ///
    /// Returns:
    ///     dict with keys: auc, fit, accuracy, sensitivity, specificity,
    ///     threshold, k (number of features), language, data_type, epoch.
    fn get_metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new_bound(py);
        dict.set_item("auc", self.inner.cls.auc)?;
        dict.set_item("fit", self.inner.fit)?;
        dict.set_item("accuracy", self.inner.cls.accuracy)?;
        dict.set_item("sensitivity", self.inner.cls.sensitivity)?;
        dict.set_item("specificity", self.inner.cls.specificity)?;
        dict.set_item("threshold", self.inner.cls.threshold)?;
        dict.set_item("k", self.inner.k)?;
        dict.set_item("language", language_name(self.inner.language))?;
        dict.set_item("data_type", data_type_name(self.inner.data_type))?;
        dict.set_item("epoch", self.inner.epoch)?;
        Ok(dict)
    }

    /// Get the model's feature indices and their coefficients.
    ///
    /// Returns:
    ///     dict mapping feature index (int) to coefficient (int: -1, 0, or 1; powers of two
    ///     for pow2). For OR languages the coefficient is the one of the feature's clause.
    fn get_features(&self) -> BTreeMap<usize, i8> {
        self.inner.features.clone()
    }

    /// Get the disjunctive clauses of an OR-language model (binary-or, ternary-or, ratio-or).
    ///
    /// Returns:
    ///     list of clauses, each a sorted list of feature indices sharing one coefficient
    ///     (see get_features), or None for classic languages.
    fn get_clauses(&self) -> Option<Vec<Vec<usize>>> {
        self.inner.clauses.clone()
    }

    /// Compute signed Jaccard dissimilarity with another Individual.
    ///
    /// Uses signed feature sets: (feature_index, coefficient_sign) pairs.
    /// Distance = 1 - |intersection| / |union|.
    ///
    /// Args:
    ///     other: Another Individual to compare against.
    ///
    /// Returns:
    ///     float in [0, 1]. 0 = identical signed feature sets, 1 = completely different.
    fn signed_jaccard_dissimilarity_with(&self, other: &Individual) -> f64 {
        self.inner.signed_jaccard_dissimilarity_with(&other.inner)
    }

    fn __repr__(&self) -> String {
        format!(
            "Individual(k={}, auc={:.4}, fit={:.4}, lang={}, dtype={})",
            self.inner.k,
            self.inner.cls.auc,
            self.inner.fit,
            language_name(self.inner.language),
            data_type_name(self.inner.data_type)
        )
    }
}

// ---------------------------------------------------------------------------
// Population wrapper
// ---------------------------------------------------------------------------

/// A collection of Individual models.
///
/// Populations are produced by each generation of the genetic algorithm
/// or each k-level of beam search.
#[pyclass]
#[derive(Clone)]
struct Population {
    inner: GPopulation,
}

#[pymethods]
impl Population {
    /// Get the number of individuals in this population.
    fn __len__(&self) -> usize {
        self.inner.individuals.len()
    }

    /// Get an individual by index.
    fn get_individual(&self, index: usize) -> PyResult<Individual> {
        if index >= self.inner.individuals.len() {
            return Err(PyValueError::new_err(format!(
                "Index {} out of range (population size: {})",
                index,
                self.inner.individuals.len()
            )));
        }
        Ok(Individual {
            inner: self.inner.individuals[index].clone(),
        })
    }

    /// Get the best individual (first in sorted population).
    fn best(&self) -> PyResult<Individual> {
        self.get_individual(0)
    }

    /// Compute pairwise signed Jaccard dissimilarity for all individuals.
    ///
    /// Returns the upper triangle of the distance matrix as a flat list
    /// (condensed form, compatible with scipy.spatial.distance.squareform).
    /// Order: d(0,1), d(0,2), ..., d(0,n-1), d(1,2), ..., d(n-2,n-1).
    ///
    /// Returns:
    ///     list of floats, length n*(n-1)/2.
    fn pairwise_tanimoto_distances(&self) -> Vec<f64> {
        let n = self.inner.individuals.len();
        let mut condensed = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in (i + 1)..n {
                condensed.push(
                    self.inner.individuals[i]
                        .signed_jaccard_dissimilarity_with(&self.inner.individuals[j]),
                );
            }
        }
        condensed
    }

    fn __repr__(&self) -> String {
        format!("Population(size={})", self.inner.individuals.len())
    }
}

// ---------------------------------------------------------------------------
// Experiment wrapper
// ---------------------------------------------------------------------------

/// Complete experiment results from a gpredomics run.
///
/// Contains all populations (generations), the final best population,
/// training/test data references, and optionally cross-validation results.
/// Collections are organized as folds x generations (1 fold for non-CV runs).
#[pyclass]
struct Experiment {
    inner: GExperiment,
}

#[pymethods]
impl Experiment {
    /// Get the number of folds (1 for non-CV runs).
    fn fold_count(&self) -> usize {
        self.inner.collections.len()
    }

    /// Get the number of generations in a given fold (default: fold 0).
    #[pyo3(signature = (fold=0))]
    fn generation_count(&self, fold: usize) -> PyResult<usize> {
        if fold >= self.inner.collections.len() {
            return Err(PyValueError::new_err(format!(
                "Fold {} out of range (total: {})",
                fold,
                self.inner.collections.len()
            )));
        }
        Ok(self.inner.collections[fold].len())
    }

    /// Get the final (best) population.
    fn best_population(&self) -> PyResult<Population> {
        match &self.inner.final_population {
            Some(pop) => Ok(Population { inner: pop.clone() }),
            None => Err(PyValueError::new_err("No final population available")),
        }
    }

    /// Get the population from a specific generation and fold.
    ///
    /// Args:
    ///     generation: 0-based generation index.
    ///     fold: 0-based fold index (default 0, use for CV runs).
    #[pyo3(signature = (generation, fold=0))]
    fn get_population(&self, generation: usize, fold: usize) -> PyResult<Population> {
        if fold >= self.inner.collections.len() {
            return Err(PyValueError::new_err(format!(
                "Fold {} out of range (total: {})",
                fold,
                self.inner.collections.len()
            )));
        }
        if generation >= self.inner.collections[fold].len() {
            return Err(PyValueError::new_err(format!(
                "Generation {} out of range (total: {})",
                generation,
                self.inner.collections[fold].len()
            )));
        }
        Ok(Population {
            inner: self.inner.collections[fold][generation].clone(),
        })
    }

    /// Get total execution time in seconds.
    fn execution_time(&self) -> f64 {
        self.inner.execution_time
    }

    /// Get the feature names from the training data.
    fn feature_names(&self) -> Vec<String> {
        self.inner.train_data.features.clone()
    }

    /// Get the sample names from the training data.
    fn sample_names(&self) -> Vec<String> {
        self.inner.train_data.samples.clone()
    }

    /// Get the full experiment results display including population, importance, and voting/jury.
    ///
    /// Returns:
    ///     String with the formatted experiment results (same output as the CLI).
    fn display_results(&self) -> String {
        self.inner.display_results()
    }

    /// Get the true class labels (y) for the training data.
    fn train_labels(&self) -> Vec<f64> {
        self.inner.train_data.y.clone()
    }

    /// Get the true class labels (y) for the test data (if available).
    fn test_labels(&self) -> PyResult<Vec<f64>> {
        match &self.inner.test_data {
            Some(td) => Ok(td.y.clone()),
            None => Err(PyValueError::new_err("No test data available")),
        }
    }

    /// Get raw prediction scores for training samples using a specific model from the best population.
    ///
    /// Args:
    ///     model_index: Index into the best population (default 0 = best model).
    ///
    /// Returns:
    ///     list of floats — one score per training sample.
    #[pyo3(signature = (model_index=0))]
    fn predict_scores_train(&self, model_index: usize) -> PyResult<Vec<f64>> {
        let pop = match &self.inner.final_population {
            Some(p) => p,
            None => return Err(PyValueError::new_err("No final population available")),
        };
        if model_index >= pop.individuals.len() {
            return Err(PyValueError::new_err(format!(
                "Model index {} out of range (population size: {})",
                model_index,
                pop.individuals.len()
            )));
        }
        Ok(pop.individuals[model_index].evaluate(&self.inner.train_data))
    }

    /// Get raw prediction scores for test samples using a specific model from the best population.
    ///
    /// Args:
    ///     model_index: Index into the best population (default 0 = best model).
    ///
    /// Returns:
    ///     list of floats — one score per test sample.
    #[pyo3(signature = (model_index=0))]
    fn predict_scores_test(&self, model_index: usize) -> PyResult<Vec<f64>> {
        let td = match &self.inner.test_data {
            Some(d) => d,
            None => return Err(PyValueError::new_err("No test data available")),
        };
        let pop = match &self.inner.final_population {
            Some(p) => p,
            None => return Err(PyValueError::new_err("No final population available")),
        };
        if model_index >= pop.individuals.len() {
            return Err(PyValueError::new_err(format!(
                "Model index {} out of range (population size: {})",
                model_index,
                pop.individuals.len()
            )));
        }
        Ok(pop.individuals[model_index].evaluate(td))
    }

    /// Get predicted classes for training samples using a specific model.
    ///
    /// Args:
    ///     model_index: Index into the best population (default 0 = best model).
    ///
    /// Returns:
    ///     list of ints (0, 1, or 2=rejected) — one per training sample.
    #[pyo3(signature = (model_index=0))]
    fn predict_classes_train(&self, model_index: usize) -> PyResult<Vec<u8>> {
        let pop = match &self.inner.final_population {
            Some(p) => p,
            None => return Err(PyValueError::new_err("No final population available")),
        };
        if model_index >= pop.individuals.len() {
            return Err(PyValueError::new_err(format!(
                "Model index {} out of range (population size: {})",
                model_index,
                pop.individuals.len()
            )));
        }
        Ok(pop.individuals[model_index].evaluate_class(&self.inner.train_data))
    }

    /// Get predicted classes for test samples using a specific model.
    ///
    /// Args:
    ///     model_index: Index into the best population (default 0 = best model).
    ///
    /// Returns:
    ///     list of ints (0, 1, or 2=rejected) — one per test sample.
    #[pyo3(signature = (model_index=0))]
    fn predict_classes_test(&self, model_index: usize) -> PyResult<Vec<u8>> {
        let td = match &self.inner.test_data {
            Some(d) => d,
            None => return Err(PyValueError::new_err("No test data available")),
        };
        let pop = match &self.inner.final_population {
            Some(p) => p,
            None => return Err(PyValueError::new_err("No final population available")),
        };
        if model_index >= pop.individuals.len() {
            return Err(PyValueError::new_err(format!(
                "Model index {} out of range (population size: {})",
                model_index,
                pop.individuals.len()
            )));
        }
        Ok(pop.individuals[model_index].evaluate_class(td))
    }

    /// Check if ACO pheromone data is available.
    fn has_pheromone(&self) -> bool {
        self.inner.aco_pheromone.is_some()
    }

    /// Get the ACO pheromone matrix as a list of dicts.
    ///
    /// Returns:
    ///     list of dicts with keys: feature_idx, feature_name, tau_positive, tau_negative, tau_total
    ///     Sorted by tau_total descending.
    fn get_pheromone<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let pheromone = match &self.inner.aco_pheromone {
            Some(p) => p,
            None => return Err(PyValueError::new_err("No ACO pheromone data available")),
        };
        let feature_names = &self.inner.train_data.features;

        let mut result = Vec::with_capacity(pheromone.len());
        for entry in pheromone {
            let dict = PyDict::new_bound(py);
            dict.set_item("feature_idx", entry.feature_idx)?;
            let name = if entry.feature_idx < feature_names.len() {
                feature_names[entry.feature_idx].clone()
            } else {
                format!("feature_{}", entry.feature_idx)
            };
            dict.set_item("feature_name", name)?;
            dict.set_item("tau_positive", entry.tau_positive)?;
            dict.set_item("tau_negative", entry.tau_negative)?;
            dict.set_item("tau_total", entry.tau_total)?;
            result.push(dict);
        }
        Ok(result)
    }

    /// Get the ACO pheromone timeline (per-iteration snapshots).
    ///
    /// Returns:
    ///     list of dicts with keys: iteration, entropy, top_features (list of [feature_idx, tau_pos, tau_neg])
    fn get_pheromone_timeline<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let timeline = match &self.inner.aco_pheromone_timeline {
            Some(t) => t,
            None => return Err(PyValueError::new_err("No ACO pheromone timeline available")),
        };
        let feature_names = &self.inner.train_data.features;

        let mut result = Vec::with_capacity(timeline.len());
        for snap in timeline {
            let dict = PyDict::new_bound(py);
            dict.set_item("iteration", snap.iteration)?;
            dict.set_item("entropy", snap.entropy)?;
            let features: Vec<(String, f64, f64)> = snap
                .top_features
                .iter()
                .map(|&(idx, tp, tn)| {
                    let name = if idx < feature_names.len() {
                        feature_names[idx].clone()
                    } else {
                        format!("feature_{}", idx)
                    };
                    (name, tp, tn)
                })
                .collect();
            dict.set_item("top_features", features)?;
            result.push(dict);
        }
        Ok(result)
    }

    /// Check if jury/voting data is available.
    fn has_jury(&self) -> bool {
        matches!(&self.inner.others, Some(ExperimentMetadata::Jury { .. }))
    }

    /// Get jury metrics as a dictionary.
    ///
    /// Returns:
    ///     dict with keys: method, expert_count, auc, accuracy, sensitivity, specificity,
    ///     rejection_rate, predicted_classes, weights.
    fn get_jury_metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let jury = match &self.inner.others {
            Some(ExperimentMetadata::Jury { jury }) => jury,
            _ => return Err(PyValueError::new_err("No jury data available")),
        };

        let dict = PyDict::new_bound(py);
        dict.set_item("method", format!("{:?}", jury.voting_method))?;
        dict.set_item("expert_count", jury.experts.individuals.len())?;
        dict.set_item("auc", jury.auc)?;
        dict.set_item("accuracy", jury.accuracy)?;
        dict.set_item("sensitivity", jury.sensitivity)?;
        dict.set_item("specificity", jury.specificity)?;
        dict.set_item("rejection_rate", jury.rejection_rate)?;

        if let Some(ref preds) = jury.predicted_classes {
            let py_preds: Vec<u8> = preds.clone();
            dict.set_item("predicted_classes", py_preds)?;
        }
        if let Some(ref weights) = jury.weights {
            dict.set_item("weights", weights.clone())?;
        }

        Ok(dict)
    }

    /// Get the jury expert population.
    fn get_jury_experts(&self) -> PyResult<Population> {
        let jury = match &self.inner.others {
            Some(ExperimentMetadata::Jury { jury }) => jury,
            _ => return Err(PyValueError::new_err("No jury data available")),
        };
        Ok(Population {
            inner: jury.experts.clone(),
        })
    }

    /// Get the per-expert per-sample vote matrix for the training data.
    ///
    /// Returns:
    ///     dict with keys:
    ///       - sample_names: list of sample names
    ///       - real_classes: list of true class labels (0/1) for each sample
    ///       - votes: list of lists, where votes[i][j] is expert j's prediction for sample i (0, 1, or 2=abstain)
    ///       - n_experts: number of experts
    ///       - expert_aucs: list of each expert's AUC
    fn get_vote_matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let jury = match &self.inner.others {
            Some(ExperimentMetadata::Jury { jury }) => jury,
            _ => return Err(PyValueError::new_err("No jury data available")),
        };

        let data = &self.inner.train_data;

        // Each expert evaluates each sample
        let expert_predictions: Vec<Vec<u8>> = jury
            .experts
            .individuals
            .iter()
            .map(|expert| expert.evaluate_class(data))
            .collect();

        let n_experts = expert_predictions.len();
        let n_samples = data.sample_len;

        // Transpose: votes[sample][expert]
        let mut votes: Vec<Vec<u8>> = Vec::with_capacity(n_samples);
        for s in 0..n_samples {
            let mut row = Vec::with_capacity(n_experts);
            for expert_pred in &expert_predictions {
                if s < expert_pred.len() {
                    row.push(expert_pred[s]);
                } else {
                    row.push(2); // abstain
                }
            }
            votes.push(row);
        }

        let expert_aucs: Vec<f64> = jury.experts.individuals.iter().map(|e| e.cls.auc).collect();

        let dict = PyDict::new_bound(py);
        dict.set_item("sample_names", data.samples.clone())?;
        dict.set_item("real_classes", data.y.clone())?;
        dict.set_item("votes", votes)?;
        dict.set_item("n_experts", n_experts)?;
        dict.set_item("expert_aucs", expert_aucs)?;

        Ok(dict)
    }

    /// Get the per-expert per-sample vote matrix for the test data (if available).
    ///
    /// Returns:
    ///     dict with same structure as get_vote_matrix(), or raises error if no test data.
    fn get_vote_matrix_test<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let jury = match &self.inner.others {
            Some(ExperimentMetadata::Jury { jury }) => jury,
            _ => return Err(PyValueError::new_err("No jury data available")),
        };

        let test_data = match &self.inner.test_data {
            Some(data) => data,
            None => return Err(PyValueError::new_err("No test data available")),
        };

        let expert_predictions: Vec<Vec<u8>> = jury
            .experts
            .individuals
            .iter()
            .map(|expert| expert.evaluate_class(test_data))
            .collect();

        let n_experts = expert_predictions.len();
        let n_samples = test_data.sample_len;

        let mut votes: Vec<Vec<u8>> = Vec::with_capacity(n_samples);
        for s in 0..n_samples {
            let mut row = Vec::with_capacity(n_experts);
            for expert_pred in &expert_predictions {
                if s < expert_pred.len() {
                    row.push(expert_pred[s]);
                } else {
                    row.push(2);
                }
            }
            votes.push(row);
        }

        let expert_aucs: Vec<f64> = jury.experts.individuals.iter().map(|e| e.cls.auc).collect();

        let dict = PyDict::new_bound(py);
        dict.set_item("sample_names", test_data.samples.clone())?;
        dict.set_item("real_classes", test_data.y.clone())?;
        dict.set_item("votes", votes)?;
        dict.set_item("n_experts", n_experts)?;
        dict.set_item("expert_aucs", expert_aucs)?;

        Ok(dict)
    }

    fn __repr__(&self) -> String {
        let gens = if !self.inner.collections.is_empty() {
            self.inner.collections[0].len()
        } else {
            0
        };
        format!(
            "Experiment(folds={}, generations={}, time={:.2}s, features={}, samples={})",
            self.inner.collections.len(),
            gens,
            self.inner.execution_time,
            self.inner.train_data.feature_len,
            self.inner.train_data.sample_len
        )
    }
}

// ---------------------------------------------------------------------------
// Multiclass experiment wrapper
// ---------------------------------------------------------------------------

fn multiclass_metrics_dict<'py>(
    py: Python<'py>,
    metrics: &GMulticlassMetrics,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new_bound(py);
    dict.set_item("accuracy", metrics.accuracy)?;
    dict.set_item("balanced_accuracy", metrics.balanced_accuracy)?;
    dict.set_item("macro_precision", metrics.macro_precision)?;
    dict.set_item("macro_recall", metrics.macro_recall)?;
    dict.set_item("macro_f1", metrics.macro_f1)?;
    dict.set_item("recall", metrics.recall.clone())?;
    dict.set_item("precision", metrics.precision.clone())?;
    dict.set_item("confusion", metrics.confusion.clone())?;
    dict.set_item("mean_submodel_auc", metrics.mean_submodel_auc)?;
    dict.set_item("submodel_auc", metrics.submodel_auc.clone())?;
    dict.set_item("submodel_accuracy", metrics.submodel_accuracy.clone())?;
    dict.set_item("n", metrics.n)?;
    Ok(dict)
}

/// Result of a multiclass run: one binary sub-model per sub-problem and the rule
/// that combines them into a class.
///
/// Classes are coded 0..K-1 in the order of ``classes()``; -1 marks a sample
/// whose class is unknown.
#[pyclass]
struct MulticlassExperiment {
    inner: GMulticlassExperiment,
}

#[pymethods]
impl MulticlassExperiment {
    /// Class names, in code order.
    fn classes(&self) -> Vec<String> {
        self.inner.model.classes.clone()
    }

    /// Class frequencies in the training data, in class order (used to settle ties).
    fn class_priors(&self) -> Vec<f64> {
        self.inner.model.class_priors.clone()
    }

    /// Decomposition used: "ovo" or "ova".
    fn strategy(&self) -> String {
        format!("{:?}", self.inner.model.strategy)
    }

    /// Aggregation rule: "vote", "vote_tie_break" or "maximization".
    fn aggregation(&self) -> String {
        format!("{:?}", self.inner.model.aggregation)
    }

    /// Variable-sharing regime: "unconstrained", "semi_constrained" or "fully_constrained".
    fn sharing(&self) -> String {
        format!("{:?}", self.inner.model.sharing)
    }

    /// Feature indices every sub-model was made to use (empty when unconstrained).
    fn core_features(&self) -> Vec<usize> {
        self.inner.model.core_features.clone()
    }

    /// Cross-validation of the whole procedure (general.cv), or None.
    ///
    /// Returns:
    ///     dict with folds (list of dicts: train and valid metrics, k, features: the
    ///     distinct feature indices of the fold's model) and accuracy,
    ///     balanced_accuracy, macro_f1 (on the left-out samples) and train_accuracy,
    ///     each a dict with mean and sd over the folds.
    fn cv<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let cv = match &self.inner.cv {
            Some(cv) => cv,
            None => return Ok(None),
        };
        let dict = PyDict::new_bound(py);
        let mut folds = Vec::with_capacity(cv.folds.len());
        for fold in &cv.folds {
            let entry = PyDict::new_bound(py);
            entry.set_item("train", multiclass_metrics_dict(py, &fold.train_metrics)?)?;
            entry.set_item("valid", multiclass_metrics_dict(py, &fold.valid_metrics)?)?;
            entry.set_item("k", fold.model.k())?;
            entry.set_item("features", fold.model.features())?;
            folds.push(entry);
        }
        dict.set_item("folds", folds)?;
        for (name, stat) in [
            ("accuracy", cv.accuracy),
            ("balanced_accuracy", cv.balanced_accuracy),
            ("macro_f1", cv.macro_f1),
            ("train_accuracy", cv.train_accuracy),
        ] {
            let entry = PyDict::new_bound(py);
            entry.set_item("mean", stat.mean)?;
            entry.set_item("sd", stat.sd)?;
            dict.set_item(name, entry)?;
        }
        Ok(Some(dict))
    }

    /// Metrics on the training data.
    ///
    /// Returns:
    ///     dict with accuracy, balanced_accuracy, macro_precision, macro_recall,
    ///     macro_f1, recall and precision (per class), confusion
    ///     (confusion[true][predicted]), mean_submodel_auc, submodel_auc,
    ///     submodel_accuracy and n (labelled samples).
    fn train_metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        multiclass_metrics_dict(py, &self.inner.train_metrics)
    }

    /// Metrics on the test data, or None when there is no test data.
    fn test_metrics<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.inner.test_metrics {
            Some(metrics) => Ok(Some(multiclass_metrics_dict(py, metrics)?)),
            None => Ok(None),
        }
    }

    /// Number of binary sub-models.
    fn submodel_count(&self) -> usize {
        self.inner.model.submodels.len()
    }

    /// The binary sub-models.
    ///
    /// Returns:
    ///     list of dicts with keys: positive and negative (class codes; negative is
    ///     None for one-vs-all, meaning "any other class"), positive_label,
    ///     negative_label, margin_sd, individual (the binary model) and, for a
    ///     z-score model, feature_means and feature_stds: the training statistics of
    ///     its features (feature index -> value), needed to score new samples.
    fn submodels<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let classes = &self.inner.model.classes;
        let mut out = Vec::with_capacity(self.inner.model.submodels.len());
        for sub in &self.inner.model.submodels {
            let dict = PyDict::new_bound(py);
            dict.set_item("positive", sub.positive)?;
            dict.set_item("negative", sub.negative)?;
            dict.set_item("positive_label", classes.get(sub.positive).cloned())?;
            dict.set_item(
                "negative_label",
                sub.negative.and_then(|c| classes.get(c).cloned()),
            )?;
            dict.set_item("margin_sd", sub.margin_sd)?;
            let used = |stats: &HashMap<usize, f64>| -> BTreeMap<usize, f64> {
                sub.individual
                    .features
                    .keys()
                    .filter_map(|f| stats.get(f).map(|v| (*f, *v)))
                    .collect()
            };
            dict.set_item("feature_means", used(&sub.feature_means))?;
            dict.set_item("feature_stds", used(&sub.feature_stds))?;
            dict.set_item(
                "individual",
                Py::new(
                    py,
                    Individual {
                        inner: sub.individual.clone(),
                    },
                )?,
            )?;
            out.push(dict);
        }
        Ok(out)
    }

    /// The binary experiment run for one sub-model (its populations, its data view).
    ///
    /// Args:
    ///     index: Sub-model index (same order as submodels()).
    fn sub_experiment(&self, index: usize) -> PyResult<Experiment> {
        self.inner
            .sub_experiments
            .get(index)
            .map(|e| Experiment { inner: e.clone() })
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "Sub-experiment index {} out of range (0..{})",
                    index,
                    self.inner.sub_experiments.len()
                ))
            })
    }

    /// Distinct feature indices used across all sub-models, sorted.
    fn features(&self) -> Vec<usize> {
        self.inner.model.features()
    }

    /// Predicted class code of every training sample.
    fn predict_train(&self) -> Vec<usize> {
        self.inner.model.predict(&self.inner.train_data)
    }

    /// Predicted class code of every test sample.
    fn predict_test(&self) -> PyResult<Vec<usize>> {
        match &self.inner.test_data {
            Some(data) => Ok(self.inner.model.predict(data)),
            None => Err(PyValueError::new_err("No test data available")),
        }
    }

    /// True class codes of the training samples (-1 = unknown).
    fn train_labels(&self) -> Vec<f64> {
        self.inner.train_data.y.clone()
    }

    /// True class codes of the test samples (-1 = unknown).
    fn test_labels(&self) -> PyResult<Vec<f64>> {
        match &self.inner.test_data {
            Some(data) => Ok(data.y.clone()),
            None => Err(PyValueError::new_err("No test data available")),
        }
    }

    /// Feature names of the training data.
    fn feature_names(&self) -> Vec<String> {
        self.inner.train_data.features.clone()
    }

    /// Sample names of the training data.
    fn sample_names(&self) -> Vec<String> {
        self.inner.train_data.samples.clone()
    }

    /// Sample names of the test data.
    fn test_sample_names(&self) -> PyResult<Vec<String>> {
        match &self.inner.test_data {
            Some(data) => Ok(data.samples.clone()),
            None => Err(PyValueError::new_err("No test data available")),
        }
    }

    /// Total execution time in seconds.
    fn execution_time(&self) -> f64 {
        self.inner.execution_time
    }

    /// Formatted results (same output as the CLI).
    fn display_results(&self) -> String {
        self.inner.display_results()
    }

    /// Save the experiment as JSON.
    fn save(&self, path: &str) -> PyResult<()> {
        self.inner
            .save_json(path)
            .map_err(|e| PyValueError::new_err(format!("Could not save experiment: {}", e)))
    }

    /// Load an experiment saved with save().
    #[staticmethod]
    fn load(path: &str) -> PyResult<MulticlassExperiment> {
        GMulticlassExperiment::load_json(path)
            .map(|inner| MulticlassExperiment { inner })
            .map_err(|e| PyValueError::new_err(format!("Could not load experiment: {}", e)))
    }

    fn __repr__(&self) -> String {
        format!(
            "MulticlassExperiment(classes={}, strategy={:?}, aggregation={:?}, submodels={}, time={:.2}s)",
            self.inner.model.classes.len(),
            self.inner.model.strategy,
            self.inner.model.aggregation,
            self.inner.model.submodels.len(),
            self.inner.execution_time
        )
    }
}

// ---------------------------------------------------------------------------
// Module-level functions
// ---------------------------------------------------------------------------

/// Run gpredomics with the given parameters (loads data from param file paths).
///
/// Args:
///     param: Param object with configuration and data file paths.
///
/// Returns:
///     Experiment object containing all results.
#[pyfunction]
fn fit(param: &Param) -> PyResult<Experiment> {
    if param.inner.general.is_multiclass() {
        return Err(PyValueError::new_err(
            "task=multiclass: use fit_multiclass(param) instead of fit(param).",
        ));
    }
    let running = Arc::new(AtomicBool::new(true));
    let inner = gpredomics::run(&param.inner, running);
    Ok(Experiment { inner })
}

/// Run a multiclass experiment (general.task = multiclass).
///
/// The K-class problem is split into binary problems (one-vs-one or one-vs-all,
/// see the ``multiclass`` section of the parameters); the algorithm named in
/// ``general.algo`` is run on each, and the best model of each is combined into
/// one multiclass model.
///
/// Args:
///     param: Param object with ``task`` set to ``multiclass``.
///
/// Returns:
///     MulticlassExperiment object.
#[pyfunction]
fn fit_multiclass(param: &Param) -> PyResult<MulticlassExperiment> {
    if !param.inner.general.is_multiclass() {
        return Err(PyValueError::new_err(
            "fit_multiclass needs general.task = multiclass (set it in the parameter file or \
             with set_string(\"task\", \"multiclass\")).",
        ));
    }
    gpredomics::param::validate_task(&param.inner).map_err(PyValueError::new_err)?;
    let running = Arc::new(AtomicBool::new(true));
    let inner = gpredomics::multiclass::run_multiclass(&param.inner, running);
    Ok(MulticlassExperiment { inner })
}

/// Initialize the Rust logger so gpredomics progress output is visible.
///
/// Must be called once before fit(). Subsequent calls are silently ignored.
/// Output goes to stderr, which can be captured by the calling process.
///
/// Args:
///     level: Log level string (default: "info"). Options: "error", "warn", "info", "debug", "trace".
#[pyfunction]
#[pyo3(signature = (level="info"))]
fn init_logger(level: &str) -> PyResult<()> {
    // flexi_logger returns Err if already initialized — silently ignore that.
    let _ = Logger::try_with_str(level)
        .map_err(|e| PyValueError::new_err(format!("Logger config error: {}", e)))?
        .write_mode(WriteMode::Direct)
        .start();
    Ok(())
}

/// Run feature filtering/evaluation without a full optimization run.
///
/// Loads data from file paths specified in the Param object, runs the Rust
/// feature evaluation pipeline (wilcoxon/ttest/bayesian_fisher + FDR correction),
/// and computes per-feature statistics (prevalence, mean, std per class).
///
/// Args:
///     param: Param object with data file paths and filtering configuration set.
///
/// Returns:
///     dict with keys: n_features, n_samples, n_classes, class_labels, class_counts,
///     feature_names, features (list of per-feature stat dicts), selected_count, method.
#[pyfunction]
fn filter_features<'py>(py: Python<'py>, param: &Param) -> PyResult<Bound<'py, PyDict>> {
    // Load data
    let mut data = GData::new();
    data.load_data(
        &param.inner.data.X,
        &param.inner.data.y,
        param.inner.data.features_in_rows,
    )
    .map_err(|e| PyValueError::new_err(format!("Failed to load data: {}", e)))?;

    // Run feature evaluation (includes statistical testing + FDR correction)
    let (class_0_features, class_1_features) = data.evaluate_features(&param.inner);

    // Build lookup: feature_index -> (class, significance)
    let mut eval_map: HashMap<usize, (u8, f64)> = HashMap::new();
    for &(idx, class, sig) in class_0_features.iter().chain(class_1_features.iter()) {
        eval_map.insert(idx, (class, sig));
    }
    let selected_count = eval_map.len();

    // Compute per-feature stats from sparse X matrix
    let features_list = PyList::empty_bound(py);
    for j in 0..data.feature_len {
        let feat_dict = PyDict::new_bound(py);
        feat_dict.set_item("index", j)?;
        feat_dict.set_item("name", &data.features[j])?;

        // Separate values by class and compute stats
        let mut sum_0: f64 = 0.0;
        let mut sum_1: f64 = 0.0;
        let mut sum_sq_0: f64 = 0.0;
        let mut sum_sq_1: f64 = 0.0;
        let mut count_nz_0: usize = 0;
        let mut count_nz_1: usize = 0;
        let mut n_0: usize = 0;
        let mut n_1: usize = 0;

        for i in 0..data.sample_len {
            let val = data.X.get(&(i, j)).copied().unwrap_or(0.0);
            if data.y[i] == 0.0 {
                n_0 += 1;
                sum_0 += val;
                sum_sq_0 += val * val;
                if val != 0.0 {
                    count_nz_0 += 1;
                }
            } else {
                n_1 += 1;
                sum_1 += val;
                sum_sq_1 += val * val;
                if val != 0.0 {
                    count_nz_1 += 1;
                }
            }
        }

        let mean_0 = if n_0 > 0 { sum_0 / n_0 as f64 } else { 0.0 };
        let mean_1 = if n_1 > 0 { sum_1 / n_1 as f64 } else { 0.0 };
        let std_0 = if n_0 > 1 {
            ((sum_sq_0 / n_0 as f64) - mean_0 * mean_0).max(0.0).sqrt()
        } else {
            0.0
        };
        let std_1 = if n_1 > 1 {
            ((sum_sq_1 / n_1 as f64) - mean_1 * mean_1).max(0.0).sqrt()
        } else {
            0.0
        };
        let prev_0 = if n_0 > 0 {
            count_nz_0 as f64 / n_0 as f64 * 100.0
        } else {
            0.0
        };
        let prev_1 = if n_1 > 0 {
            count_nz_1 as f64 / n_1 as f64 * 100.0
        } else {
            0.0
        };

        // Overall stats
        let n_total = n_0 + n_1;
        let mean_all = if n_total > 0 {
            (sum_0 + sum_1) / n_total as f64
        } else {
            0.0
        };
        let sum_sq_all = sum_sq_0 + sum_sq_1;
        let std_all = if n_total > 1 {
            ((sum_sq_all / n_total as f64) - mean_all * mean_all)
                .max(0.0)
                .sqrt()
        } else {
            0.0
        };
        let prev_all = if n_total > 0 {
            (count_nz_0 + count_nz_1) as f64 / n_total as f64 * 100.0
        } else {
            0.0
        };

        feat_dict.set_item("mean", mean_all)?;
        feat_dict.set_item("std", std_all)?;
        feat_dict.set_item("prevalence", prev_all)?;
        feat_dict.set_item("mean_0", mean_0)?;
        feat_dict.set_item("mean_1", mean_1)?;
        feat_dict.set_item("std_0", std_0)?;
        feat_dict.set_item("std_1", std_1)?;
        feat_dict.set_item("prevalence_0", prev_0)?;
        feat_dict.set_item("prevalence_1", prev_1)?;

        // Evaluation results (class assignment + significance)
        if let Some(&(class, sig)) = eval_map.get(&j) {
            feat_dict.set_item("selected", true)?;
            feat_dict.set_item("class", class)?;
            feat_dict.set_item("significance", sig)?;
        } else {
            feat_dict.set_item("selected", false)?;
            feat_dict.set_item("class", 2u8)?; // not significant
            feat_dict.set_item("significance", py.None())?;
        }

        features_list.append(feat_dict)?;
    }

    // Build class counts
    let class_counts = PyDict::new_bound(py);
    let mut c0: usize = 0;
    let mut c1: usize = 0;
    for &y_val in &data.y {
        if y_val == 0.0 {
            c0 += 1;
        } else {
            c1 += 1;
        }
    }
    if data.classes.len() >= 2 {
        class_counts.set_item(&data.classes[0], c0)?;
        class_counts.set_item(&data.classes[1], c1)?;
    } else {
        class_counts.set_item("0", c0)?;
        class_counts.set_item("1", c1)?;
    }

    // Method name
    let method_name = format!("{:?}", param.inner.data.feature_selection_method);

    // Build result
    let result = PyDict::new_bound(py);
    result.set_item("n_features", data.feature_len)?;
    result.set_item("n_samples", data.sample_len)?;
    result.set_item("n_classes", data.classes.len())?;
    result.set_item("class_labels", &data.classes)?;
    result.set_item("class_counts", class_counts)?;
    result.set_item("feature_names", &data.features)?;
    result.set_item("features", features_list)?;
    result.set_item("selected_count", selected_count)?;
    result.set_item("method", method_name)?;

    Ok(result)
}

/// Python module for gpredomicspy
#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Param>()?;
    m.add_class::<Individual>()?;
    m.add_class::<Population>()?;
    m.add_class::<Experiment>()?;
    m.add_class::<MulticlassExperiment>()?;
    m.add_function(wrap_pyfunction!(fit, m)?)?;
    m.add_function(wrap_pyfunction!(fit_multiclass, m)?)?;
    m.add_function(wrap_pyfunction!(filter_features, m)?)?;
    m.add_function(wrap_pyfunction!(init_logger, m)?)?;
    Ok(())
}
