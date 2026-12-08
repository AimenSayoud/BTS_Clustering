"""
Hierarchical Clustering with Dask Optimization
==============================================

Optimized hierarchical clustering parameter evaluation using Dask for parallel processing.
Features batched parameter evaluation, memory-efficient data handling,
and streamlined validation using silhouette score.
"""

import pandas as pd
import numpy as np
import logging
import time
import math
from typing import List, Dict, Tuple, Optional, Any, Union, Callable
from itertools import product
from contextlib import contextmanager

# Set up logging
logger = logging.getLogger(__name__)

# Global flag to check if Dask is available
DASK_AVAILABLE = False

# Define fallback functions
def delayed_fallback(func: Callable) -> Callable:
    """Fallback implementation when Dask is not available."""
    return func

def compute_fallback(*args: Any) -> tuple:
    """Fallback implementation when Dask is not available."""
    return args

def annotate_fallback(**kwargs):
    """Fallback implementation when Dask is not available."""
    return contextmanager(lambda: (yield))()

# Try importing Dask components
try:
    import dask
    from dask.distributed import Client, as_completed
    from dask import delayed as dask_delayed
    from dask import compute as dask_compute
    from dask import annotate as dask_annotate
    DASK_AVAILABLE = True
    
    delayed = dask_delayed
    compute = dask_compute
    annotate = dask_annotate
    
    logger.info("Dask available for hierarchical clustering optimization")
except ImportError:
    delayed = delayed_fallback
    compute = compute_fallback
    annotate = annotate_fallback
    logger.warning("Dask not available. Using fallback implementations.")

# Sklearn imports
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Import configuration modules (assuming they exist)
try:
    from .dask_config import DaskManager, get_dask_config, performance_timer
    from .static_config import get_static_dask_manager_config
except ImportError:
    # Fallback implementations for missing config modules
    def get_dask_config(**kwargs):
        return contextmanager(lambda: (yield type('DM', (), {'start_cluster': lambda: None})))()
    
    def get_static_dask_manager_config(operation_type='clustering'):
        return {'n_workers': 2, 'threads_per_worker': 2}
    
    def performance_timer(name):
        return contextmanager(lambda: (yield))()


class BatchedParameterEvaluator:
    """
    Batched parameter evaluation for optimal task granularity.
    
    Groups multiple parameter combinations into single tasks to achieve
    the recommended >100ms task duration and minimize scheduler overhead.
    """
    
    def __init__(self, min_task_duration_ms: int = 100, max_batch_size: int = 10):
        """
        Initialize batched evaluator.
        
        Parameters
        ----------
        min_task_duration_ms : int
            Minimum task duration in milliseconds
        max_batch_size : int
            Maximum parameters per batch
        """
        self.min_task_duration_ms = min_task_duration_ms
        self.max_batch_size = max_batch_size
    
    def estimate_task_duration(self, n_samples: int) -> float:
        """
        Estimate hierarchical clustering task duration based on data size.
        
        Parameters
        ----------
        n_samples : int
            Number of data samples
            
        Returns
        -------
        float
            Estimated duration in milliseconds per parameter combination
        """
        # Empirical estimate: 2.0ms per sample for hierarchical clustering (more expensive than K-means)
        duration_per_param = 2.0 * n_samples
        return max(10, duration_per_param)  # Minimum 10ms
    
    def calculate_optimal_batch_size(self, n_samples: int) -> int:
        """Calculate optimal batch size to achieve minimum task duration."""
        estimated_duration = self.estimate_task_duration(n_samples)
        
        if estimated_duration >= self.min_task_duration_ms:
            return 1  # Single parameter per task is sufficient
        
        # Calculate how many parameters needed to reach minimum duration
        batch_size = math.ceil(self.min_task_duration_ms / estimated_duration)
        return min(batch_size, self.max_batch_size)


class HierarchicalEvaluator:
    """
    Hierarchical clustering parameter evaluator with Dask optimization.
    
    Features:
    - Batched parameter evaluation for optimal task granularity
    - Memory-efficient data handling with client.scatter()
    - Resource-aware scheduling with annotations
    - Silhouette-based validation only (streamlined approach)
    """
    
    def __init__(self, client: Optional[Client] = None):
        """
        Initialize the evaluator.
        
        Parameters
        ----------
        client : Optional[Client]
            Dask client for distributed computing
        """
        self.client = client
        self.evaluator = BatchedParameterEvaluator()
    
    def scatter_data_if_large(self, X: np.ndarray, threshold_mb: float = 50.0) -> Union[np.ndarray, Any]:
        """
        Scatter data to workers if it's large to avoid repeated transmission.
        
        Parameters
        ----------
        X : np.ndarray
            Data array
        threshold_mb : float
            Size threshold in MB for scattering
            
        Returns
        -------
        Union[np.ndarray, Future]
            Original array or scattered future
        """
        data_size_mb = X.nbytes / (1024 * 1024)
        
        if self.client and data_size_mb > threshold_mb:
            logger.info(f"Scattering {data_size_mb:.1f}MB data to workers for efficiency")
            return self.client.scatter(X, broadcast=True)
        
        return X


@delayed
def _evaluate_hierarchical_batch(X: np.ndarray, 
                                param_combinations: List[Tuple[int, str]]) -> List[Dict[str, Any]]:
    """
    Delayed function to evaluate multiple Hierarchical clustering parameters in a batch.
    Only calculates essential silhouette metric for parameter selection.
    
    Parameters
    ----------
    X : np.ndarray
        Standardized feature matrix
    param_combinations : List[Tuple[int, str]]
        List of (n_clusters, method) combinations to evaluate
        
    Returns
    -------
    List[Dict[str, Any]]
        List of evaluation metrics for each parameter combination
    """
    results = []
    
    for n_clusters, method in param_combinations:
        try:
            # Fit Hierarchical clustering
            hierarchical = AgglomerativeClustering(
                n_clusters=n_clusters,
                linkage=method,
                compute_distances=False  # Memory optimization
            )
            labels = hierarchical.fit_predict(X)
            
            metrics = {
                'n_clusters': n_clusters,
                'method': method
            }
            
            # Calculate essential silhouette metric only
            unique_labels = np.unique(labels)
            n_clusters_found = len(unique_labels)
            
            if n_clusters > 1 and n_clusters_found > 1:
                try:
                    metrics['silhouette'] = float(silhouette_score(X, labels))
                except Exception as e:
                    logger.warning(f"Error calculating silhouette for n_clusters={n_clusters}, method={method}: {e}")
                    metrics['silhouette'] = -1.0
            else:
                metrics['silhouette'] = -1.0
                
            metrics['n_clusters_found'] = n_clusters_found
            results.append(metrics)
            
        except Exception as e:
            logger.error(f"Error evaluating hierarchical n_clusters={n_clusters}, method={method}: {e}")
            results.append({
                'n_clusters': n_clusters, 'method': method, 'silhouette': -1.0,
                'n_clusters_found': 0
            })
    
    return results


def _evaluate_hierarchical_single(X: np.ndarray, n_clusters: int, method: str) -> Dict[str, Any]:
    """
    Evaluate a single hierarchical clustering configuration with essential metrics only.
    
    Parameters
    ----------
    X : np.ndarray
        Feature matrix
    n_clusters : int
        Number of clusters
    method : str
        Linkage method
        
    Returns
    -------
    Dict[str, Any]
        Evaluation metrics
    """
    try:
        clusterer = AgglomerativeClustering(
            n_clusters=n_clusters, 
            linkage=method,
            compute_distances=False
        )
        labels = clusterer.fit_predict(X)
        
        # Calculate only silhouette metric
        unique_labels = np.unique(labels)
        n_clusters_found = len(unique_labels)
        
        if n_clusters > 1 and n_clusters_found > 1:
            silhouette = silhouette_score(X, labels)
        else:
            silhouette = -1.0
        
        return {
            'n_clusters': n_clusters,
            'method': method,
            'silhouette': silhouette,
            'n_clusters_found': n_clusters_found
        }
        
    except Exception as e:
        logger.warning(f"Error evaluating hierarchical clustering with {n_clusters} clusters, {method} method: {e}")
        return {
            'n_clusters': n_clusters,
            'method': method,
            'silhouette': -1.0,
            'n_clusters_found': 0
        }


def determine_hierarchical_parameters(df: pd.DataFrame, 
                                    features: List[str],
                                    methods: List[str] = ['ward'],
                                    max_clusters: int = 10,
                                    standardize: bool = True,
                                    max_samples: int = 1000,
                                    use_dask: bool = True,
                                    dask_config: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Determine optimal hierarchical clustering parameters using streamlined validation.
    
    Uses only silhouette score for parameter selection to minimize computational overhead.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data to cluster
    features : List[str]
        Feature columns to use
    methods : List[str]
        Linkage methods to evaluate
    max_clusters : int
        Maximum number of clusters to evaluate
    standardize : bool
        Whether to standardize features
    max_samples : int
        Maximum samples for parameter determination
    use_dask : bool
        Whether to use Dask acceleration
    dask_config : Optional[Dict]
        Dask configuration
        
    Returns
    -------
    Dict[str, Any]
        Parameter evaluation results with best parameters
    """
    # Sample data if too large
    if len(df) > max_samples:
        df_sample = df.sample(n=max_samples, random_state=42)
        logger.info(f"Sampled {max_samples} points from {len(df)} for parameter evaluation")
    else:
        df_sample = df
    
    X = df_sample[features].values
    n_samples = len(X)
    
    if standardize:
        X = StandardScaler().fit_transform(X)
    
    # Generate parameter combinations
    cluster_range = list(range(2, min(max_clusters + 1, n_samples)))
    param_combinations = list(product(cluster_range, methods))
    
    # Auto-disable Dask for small parameter spaces
    if len(param_combinations) < 4 or n_samples < 200:
        use_dask = False
        logger.info("Small parameter space or dataset, using sequential processing")
    
    if use_dask and not DASK_AVAILABLE:
        logger.warning("Dask not available, falling back to sequential processing")
        use_dask = False
    
    with performance_timer(f"Hierarchical parameter evaluation ({len(param_combinations)} combinations)"):
        if use_dask:
            logger.info(f"Evaluating hierarchical parameters using Dask")
            
            # Use static configuration
            config_params = get_static_dask_manager_config(operation_type='clustering')
            
            # Override with user-provided config if supplied (except worker count)
            if dask_config:
                for key, value in dask_config.items():
                    if key != 'n_workers':  # Preserve static worker count
                        config_params[key] = value
            
            logger.info(f"Hierarchical Dask configuration: {config_params}")
            
            dask_manager = get_dask_config(**config_params)
            
            try:
                with dask_manager as dm:
                    client = dm.start_cluster()
                    
                    if client:
                        evaluator = HierarchicalEvaluator(client)
                        
                        # Scatter data
                        X_scattered = evaluator.scatter_data_if_large(X)
                        
                        # Calculate batch size
                        batch_size = evaluator.evaluator.calculate_optimal_batch_size(n_samples)
                        logger.info(f"Using batch size of {batch_size} for optimal task granularity")
                        
                        # Create batches
                        param_batches = [
                            param_combinations[i:i+batch_size] 
                            for i in range(0, len(param_combinations), batch_size)
                        ]
                        
                        # Create delayed tasks with memory annotations
                        with annotate(resources={'memory': '2GB'}):  # Hierarchical needs more memory
                            tasks = [
                                _evaluate_hierarchical_batch(X_scattered, batch)
                                for batch in param_batches
                            ]
                        
                        # Execute tasks
                        start_time = time.time()
                        
                        batch_results = []
                        for i, task in enumerate(tasks):
                            try:
                                result = task.compute()
                                batch_results.append(result)
                            except Exception as task_e:
                                logger.error(f"Task {i} execution failed: {task_e}")
                                batch_results.append([])
                        
                        # Flatten results
                        results = []
                        for batch_result in batch_results:
                            if isinstance(batch_result, list):
                                results.extend(batch_result)
                        
                        computation_time = time.time() - start_time
                        logger.info(f"Dask hierarchical evaluation completed in {computation_time:.2f} seconds")
                        
                    else:
                        use_dask = False
                        
            except Exception as e:
                logger.error(f"Dask computation failed: {e}. Falling back to sequential.", exc_info=True)
                use_dask = False
        
        if not use_dask:
            # Sequential processing fallback
            logger.info(f"Evaluating hierarchical parameters sequentially")
            start_time = time.time()
            
            results = []
            for n_clusters, method in param_combinations:
                try:
                    result = _evaluate_hierarchical_single(X, n_clusters, method)
                    results.append(result)
                except Exception as e:
                    logger.warning(f"Failed to evaluate {method} with {n_clusters} clusters: {e}")
                    continue
            
            computation_time = time.time() - start_time
            logger.info(f"Sequential hierarchical evaluation completed in {computation_time:.2f} seconds")
    
    # Process results
    if not results:
        logger.warning("No valid results from hierarchical evaluation, using fallback")
        return {
            'best_params': {'n_clusters': 2, 'method': 'ward'},
            'best_silhouette': 0.3,
            'method': 'fallback',
            'all_results': [],
            'n_evaluated': 0,
            'n_valid': 0
        }
    
    # Find best parameters based on silhouette score only
    best_result = max(results, key=lambda x: x.get('silhouette', -1))
    
    logger.info(f"Best hierarchical parameters: {best_result['n_clusters']} clusters, "
               f"{best_result['method']} method (silhouette: {best_result['silhouette']:.3f})")
    
    return {
        'best_params': {
            'n_clusters': best_result['n_clusters'],
            'method': best_result['method']
        },
        'best_silhouette': best_result['silhouette'],
        'method': 'dask' if use_dask else 'sequential',
        'all_results': results,
        'n_evaluated': len(param_combinations),
        'n_valid': len(results)
    }


def fit_hierarchical_with_optimal_params(df: pd.DataFrame,
                                        features: List[str],
                                        n_clusters: int,
                                        method: str = 'ward',
                                        standardize: bool = True) -> Tuple[AgglomerativeClustering, np.ndarray, Optional[StandardScaler]]:
    """
    Fit hierarchical clustering with optimal parameters.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data to cluster
    features : List[str]
        Feature columns to use
    n_clusters : int
        Number of clusters
    method : str
        Linkage method
    standardize : bool
        Whether to standardize features
        
    Returns
    -------
    Tuple[AgglomerativeClustering, np.ndarray, Optional[StandardScaler]]
        (fitted_model, cluster_labels, scaler_or_none)
    """
    X = df[features].values
    scaler = None
    
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    
    # Fit final model with optimized parameters
    hierarchical = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=method,
        compute_distances=False  # Memory optimization for large datasets
    )
    
    labels = hierarchical.fit_predict(X)
    
    logger.info(f"Final hierarchical model fitted with {n_clusters} clusters using {method} linkage")
    
    return hierarchical, labels, scaler


def get_cluster_hierarchy(df: pd.DataFrame,
                         features: List[str],
                         method: str = 'ward',
                         standardize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get full cluster hierarchy (dendrogram) for visualization.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data to cluster
    features : List[str]
        Feature columns to use
    method : str
        Linkage method
    standardize : bool
        Whether to standardize features
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (linkage_matrix, feature_matrix)
    """
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import pdist
    
    X = df[features].values
    
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    
    # Compute distance matrix and linkage
    distances = pdist(X, metric='euclidean')
    linkage_matrix = linkage(distances, method=method)
    
    logger.info(f"Computed hierarchy with {method} linkage for {len(df)} samples")
    
    return linkage_matrix, X


def analyze_cluster_stability(df: pd.DataFrame,
                             features: List[str],
                             n_clusters: int,
                             method: str = 'ward',
                             n_iterations: int = 10,
                             sample_fraction: float = 0.8) -> Dict[str, float]:
    """
    Analyze cluster stability using bootstrap sampling.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data to cluster
    features : List[str]
        Feature columns to use
    n_clusters : int
        Number of clusters
    method : str
        Linkage method
    n_iterations : int
        Number of bootstrap iterations
    sample_fraction : float
        Fraction of data to sample in each iteration
        
    Returns
    -------
    Dict[str, float]
        Stability metrics
    """
    from sklearn.metrics import adjusted_rand_score
    
    X = df[features].values
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    n_samples = len(X)
    sample_size = int(n_samples * sample_fraction)
    
    # Fit reference clustering on full dataset
    ref_model = AgglomerativeClustering(n_clusters=n_clusters, linkage=method)
    ref_labels = ref_model.fit_predict(X)
    
    stability_scores = []
    
    for i in range(n_iterations):
        # Bootstrap sample
        indices = np.random.choice(n_samples, size=sample_size, replace=False)
        X_sample = X[indices]
        
        # Fit clustering on sample
        sample_model = AgglomerativeClustering(n_clusters=n_clusters, linkage=method)
        sample_labels = sample_model.fit_predict(X_sample)
        
        # Compare with reference labels (for sampled points)
        ref_labels_sample = ref_labels[indices]
        stability_score = adjusted_rand_score(ref_labels_sample, sample_labels)
        stability_scores.append(stability_score)
    
    stability_metrics = {
        'mean_stability': np.mean(stability_scores),
        'std_stability': np.std(stability_scores),
        'min_stability': np.min(stability_scores),
        'max_stability': np.max(stability_scores)
    }
    
    logger.info(f"Cluster stability analysis: mean={stability_metrics['mean_stability']:.3f}, "
               f"std={stability_metrics['std_stability']:.3f}")
    
    return stability_metrics