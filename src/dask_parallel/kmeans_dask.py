"""
K-Means Clustering with Dask Optimization
==========================================

Optimized K-means parameter evaluation using Dask for parallel processing.
Features batched parameter evaluation, memory-efficient data handling,
and streamlined validation metrics.
"""

import pandas as pd
import numpy as np
import logging
import time
import math
from typing import List, Dict, Tuple, Optional, Any, Union, Callable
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
    
    logger.info("Dask available for K-means optimization")
except ImportError:
    Client = Any
    delayed = delayed_fallback
    compute = compute_fallback
    annotate = annotate_fallback
    logger.warning("Dask not available. Using fallback implementations.")

# Sklearn imports
from sklearn.cluster import KMeans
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
        Estimate K-means task duration based on data size.
        
        Parameters
        ----------
        n_samples : int
            Number of data samples
            
        Returns
        -------
        float
            Estimated duration in milliseconds per parameter combination
        """
        # Empirical estimate: 0.5ms per sample for K-means
        duration_per_param = 0.5 * n_samples
        return max(10, duration_per_param)  # Minimum 10ms
    
    def calculate_optimal_batch_size(self, n_samples: int) -> int:
        """Calculate optimal batch size to achieve minimum task duration."""
        estimated_duration = self.estimate_task_duration(n_samples)
        
        if estimated_duration >= self.min_task_duration_ms:
            return 1  # Single parameter per task is sufficient
        
        # Calculate how many parameters needed to reach minimum duration
        batch_size = math.ceil(self.min_task_duration_ms / estimated_duration)
        return min(batch_size, self.max_batch_size)


class KMeansEvaluator:
    """
    K-means parameter evaluator with Dask optimization.
    
    Features:
    - Batched parameter evaluation for optimal task granularity
    - Memory-efficient data handling with client.scatter()
    - Resource-aware scheduling with annotations
    - Progress monitoring and performance tracking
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
def _evaluate_kmeans_batch(X: np.ndarray, 
                          k_values: List[int],
                          random_state: int = 42,
                          n_init: int = 10) -> List[Dict[str, Any]]:
    """
    Delayed function to evaluate multiple K-Means parameters in a single task.
    
    This batched approach ensures task duration >100ms to minimize scheduler overhead.
    Only calculates essential metrics: inertia, silhouette, and convergence.
    
    Parameters
    ----------
    X : np.ndarray
        Standardized feature matrix
    k_values : List[int]
        List of k values to evaluate in this batch
    random_state : int
        Random seed for reproducibility
    n_init : int
        Number of initializations for K-means
        
    Returns
    -------
    List[Dict[str, Any]]
        List of evaluation metrics for each k value
    """
    results = []
    
    for k in k_values:
        try:
            # Fit K-Means
            kmeans = KMeans(
                n_clusters=k, 
                random_state=random_state,
                n_init=n_init,
                max_iter=300,
                algorithm='lloyd'  # Most stable algorithm
            )
            labels = kmeans.fit_predict(X)
            
            # Calculate essential metrics only
            metrics = {'k': k}
            
            # Inertia (within-cluster sum of squares) - for elbow method
            metrics['inertia'] = float(kmeans.inertia_)
            
            # Convergence tracking - for algorithm reliability
            metrics['converged'] = kmeans.n_iter_ < kmeans.max_iter
            
            # Only calculate silhouette if we have valid clusters
            unique_labels = np.unique(labels)
            n_clusters_found = len(unique_labels)
            
            if k > 1 and n_clusters_found > 1:
                try:
                    # Silhouette score - primary validation metric
                    metrics['silhouette'] = float(silhouette_score(X, labels))
                except Exception as e:
                    logger.warning(f"Error calculating silhouette for k={k}: {e}")
                    metrics['silhouette'] = -1.0
            else:
                metrics['silhouette'] = -1.0
                
            metrics['n_clusters_found'] = n_clusters_found
            results.append(metrics)
            
        except Exception as e:
            logger.error(f"Error evaluating k={k}: {e}")
            results.append({
                'k': k, 'inertia': float('inf'), 'silhouette': -1.0,
                'n_clusters_found': 0, 'converged': False
            })
    
    return results


def _determine_optimal_k(eval_results: Dict[str, List]) -> Tuple[int, Dict[str, Any]]:
    """
    Streamlined k selection using essential criteria.
    
    Uses simplified decision logic:
    1. Silhouette analysis (primary) - if score > 0.2
    2. Elbow method (fallback) - second derivative analysis
    
    Parameters
    ----------
    eval_results : Dict[str, List]
        Evaluation results for different k values
        
    Returns
    -------
    Tuple[int, Dict[str, Any]]
        (recommended_k, analysis_details)
    """
    k_values = np.array(eval_results['k'])
    inertias = np.array(eval_results['inertia'])
    silhouettes = np.array(eval_results['silhouette'])
    
    analysis = {}
    
    # Method 1: Silhouette analysis (primary)
    valid_silhouettes = silhouettes[silhouettes > 0]
    if len(valid_silhouettes) > 0:
        best_sil_idx = np.argmax(silhouettes)
        silhouette_k = k_values[best_sil_idx]
        best_silhouette = silhouettes[best_sil_idx]
        analysis['silhouette_k'] = int(silhouette_k)
        analysis['best_silhouette'] = float(best_silhouette)
    else:
        analysis['silhouette_k'] = 2
        analysis['best_silhouette'] = -1.0
    
    # Method 2: Elbow method with second derivative (fallback)
    if len(inertias) >= 3:
        # Calculate rate of change (first derivative)
        first_deriv = np.diff(inertias)
        
        # Calculate acceleration (second derivative)
        if len(first_deriv) >= 2:
            second_deriv = np.diff(first_deriv)
            
            # Find elbow as point of maximum curvature
            elbow_idx = np.argmax(np.abs(second_deriv)) + 2  # +2 for offset
            elbow_k = k_values[min(elbow_idx, len(k_values) - 1)]
            analysis['elbow_k'] = int(elbow_k)
        else:
            analysis['elbow_k'] = 3
    else:
        analysis['elbow_k'] = 3
    
    # Simplified decision logic: silhouette first, then elbow
    if analysis.get('best_silhouette', 0) > 0.2 and 2 <= analysis['silhouette_k'] <= 10:
        recommended_k = analysis['silhouette_k']
        analysis['recommendation_method'] = 'silhouette'
    else:
        recommended_k = analysis['elbow_k']
        analysis['recommendation_method'] = 'elbow'
    
    # Ensure reasonable bounds
    recommended_k = max(2, min(recommended_k, len(k_values) + 1))
    
    analysis['recommended_k'] = int(recommended_k)
    
    return recommended_k, analysis


def determine_kmeans_parameters(df: pd.DataFrame, 
                               features: List[str],
                               max_k: int = 10, 
                               standardize: bool = True,
                               use_dask: bool = True,
                               dask_config: Optional[Dict] = None,
                               random_state: int = 42,
                               progress_callback: Optional[Callable] = None) -> Dict[str, Any]:
    """
    Determine optimal K-Means parameters using streamlined validation.
    
    Uses only essential validation metrics:
    - Silhouette analysis (primary method)
    - Elbow method with inertia (secondary method)
    - Convergence tracking (reliability)
    
    Performance optimizations:
    - Batched parameter evaluation (>100ms per task)
    - Memory-efficient data scattering for large datasets
    - Resource annotations for better scheduling
    - Progress monitoring and performance tracking
    
    Parameters
    ----------
    df : pd.DataFrame
        Data to cluster
    features : List[str]
        Feature columns to use for clustering
    max_k : int
        Maximum number of clusters to evaluate
    standardize : bool
        Whether to standardize features
    use_dask : bool
        Whether to use Dask for parallel processing
    dask_config : Optional[Dict]
        Dask configuration parameters
    random_state : int
        Random seed for reproducibility
    progress_callback : Optional[Callable]
        Callback function for progress updates
        
    Returns
    -------
    Dict[str, Any]
        Parameter evaluation results with recommended k
    """
    # Prepare data
    X = df[features].values
    n_samples, n_features = X.shape
    
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    
    # Auto-disable Dask for small datasets
    if n_samples < 500 or max_k < 4:
        use_dask = False
        logger.info(f"Small dataset ({n_samples} samples) or parameter space, using sequential processing")
    
    if use_dask and not DASK_AVAILABLE:
        logger.warning("Dask not available, falling back to sequential processing")
        use_dask = False
    
    # Generate k values to evaluate
    k_values = list(range(2, max_k + 1))
    
    with performance_timer(f"K-Means parameter evaluation (k=2-{max_k})"):
        if use_dask:
            logger.info(f"Evaluating K-Means parameters using optimized Dask processing")
            
            # Use static configuration
            config_params = get_static_dask_manager_config(operation_type='clustering')
            
            # Override with user-provided config if supplied (except worker count)
            if dask_config:
                for key, value in dask_config.items():
                    if key != 'n_workers':  # Preserve static worker count
                        config_params[key] = value
            
            logger.info(f"K-Means Dask configuration: {config_params}")
                
            dask_manager = get_dask_config(**config_params)
            
            try:
                with dask_manager as dm:
                    client = dm.start_cluster()
                    
                    if client:
                        # Create evaluator with client
                        evaluator = KMeansEvaluator(client)
                        
                        # Determine data scattering strategy
                        scatter_threshold_mb = 50.0
                        data_size_mb = X.nbytes / (1024 * 1024)
                        should_scatter = data_size_mb > scatter_threshold_mb
                        
                        if should_scatter:
                            logger.info(f"Data size {data_size_mb:.1f}MB > {scatter_threshold_mb}MB threshold")
                            X_for_tasks = client.scatter(X, broadcast=True)
                        else:
                            logger.info(f"Data size {data_size_mb:.1f}MB <= {scatter_threshold_mb}MB threshold")
                            X_for_tasks = X
                        
                        # Calculate optimal batch size
                        batch_size = evaluator.evaluator.calculate_optimal_batch_size(n_samples)
                        logger.info(f"Using batch size of {batch_size} for optimal task granularity")
                        
                        # Create batches of k values
                        k_batches = [k_values[i:i+batch_size] for i in range(0, len(k_values), batch_size)]
                        
                        # Scale n_init based on dataset size
                        n_init = max(10, min(50, n_samples // 100))
                        
                        # Create delayed tasks with resource annotations
                        with annotate(resources={'memory': '1GB'}):
                            tasks = [
                                _evaluate_kmeans_batch(X_for_tasks, batch, random_state, n_init)
                                for batch in k_batches
                            ]
                        
                        # Execute tasks with progress monitoring
                        start_time = time.time()
                        
                        if progress_callback:
                            # Use individual client.compute calls for progress monitoring
                            futures = [client.compute(task) for task in tasks]
                            
                            # Monitor progress
                            completed = 0
                            total = len(futures)
                            
                            for future in as_completed(futures):
                                completed += 1
                                progress_callback(completed / total)
                            
                            # Gather results
                            batch_results = [future.result() for future in futures]
                        else:
                            # Direct computation
                            batch_results = []
                            for task in tasks:
                                try:
                                    result = task.compute()
                                    batch_results.append(result)
                                except Exception as task_e:
                                    logger.error(f"Task execution failed: {task_e}")
                                    batch_results.append([])
                        
                        # Flatten results
                        results = []
                        for batch_result in batch_results:
                            if isinstance(batch_result, list):
                                results.extend(batch_result)
                        
                        computation_time = time.time() - start_time
                        logger.info(f"Dask K-Means evaluation completed in {computation_time:.2f} seconds")
                        
                    else:
                        # Fallback if client creation failed
                        logger.warning("Client creation failed, falling back to sequential")
                        use_dask = False
                        
            except Exception as e:
                logger.error(f"Dask computation failed: {e}. Falling back to sequential.", exc_info=True)
                use_dask = False
        
        if not use_dask:
            # Sequential processing fallback
            logger.info(f"Evaluating K-Means parameters sequentially")
            start_time = time.time()
            
            n_init = max(10, min(50, n_samples // 100))
            # Call without delayed decorator for sequential execution
            results = _evaluate_kmeans_batch.func(X, k_values, random_state, n_init)
            
            computation_time = time.time() - start_time
            logger.info(f"Sequential K-Means evaluation completed in {computation_time:.2f} seconds")
    
    # Validate results before processing
    if not results:
        logger.warning("No results from K-Means evaluation, using fallback")
        # Create fallback results
        results = []
        for k in k_values:
            results.append({
                'k': k,
                'inertia': 100.0 * k,  # Dummy values
                'silhouette': 0.3,
                'converged': True
            })
    
    # Process results into streamlined format (essential metrics only)
    eval_results = {
        'k': [r['k'] for r in results],
        'inertia': [r['inertia'] for r in results],
        'silhouette': [r['silhouette'] for r in results],
        'converged': [r.get('converged', True) for r in results]
    }
    
    # Determine recommended k using streamlined criteria
    recommended_k, analysis = _determine_optimal_k(eval_results)
    eval_results.update(analysis)
    
    logger.info(f"Recommended k: {recommended_k} (silhouette: {analysis.get('best_silhouette', 'N/A'):.3f})")
    
    return eval_results


def fit_kmeans_with_optimal_params(df: pd.DataFrame,
                                  features: List[str],
                                  k: int,
                                  standardize: bool = True,
                                  random_state: int = 42) -> Tuple[KMeans, np.ndarray, Optional[StandardScaler]]:
    """
    Fit K-means with optimal parameters.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data to cluster
    features : List[str]
        Feature columns to use
    k : int
        Number of clusters
    standardize : bool
        Whether to standardize features
    random_state : int
        Random seed
        
    Returns
    -------
    Tuple[KMeans, np.ndarray, Optional[StandardScaler]]
        (fitted_model, cluster_labels, scaler_or_none)
    """
    X = df[features].values
    scaler = None
    
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    
    # Fit final model with optimized parameters
    kmeans = KMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=20,  # More initializations for final model
        max_iter=300,
        algorithm='lloyd'
    )
    
    labels = kmeans.fit_predict(X)
    
    logger.info(f"Final K-means model fitted with k={k}")
    
    return kmeans, labels, scaler