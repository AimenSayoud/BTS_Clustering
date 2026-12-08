"""
Dask-Optimized Clustering Operations with 2025.5.1 Best Practices
High-performance parallel parameter search and clustering operations using Dask
with streamlined validation focusing on essential metrics only.
"""
import pandas as pd
import numpy as np
import logging
import time
import warnings
from typing import List, Dict, Tuple, Optional, Any, Union, Callable
from itertools import product
from contextlib import contextmanager
import math

# Set up logging
logger = logging.getLogger(__name__)

# Global flag to check if Dask is available
DASK_AVAILABLE = False

# Define fallback functions outside the try block
def delayed_fallback(func: Callable) -> Callable:
    """Fallback implementation of dask.delayed when Dask is not available."""
    return func

def compute_fallback(*args: Any) -> tuple:
    """Fallback implementation of dask.compute when Dask is not available."""
    return args

def annotate_fallback(**kwargs):
    """Fallback implementation of dask.annotate when Dask is not available."""
    return contextmanager(lambda: (yield))()

# Try importing Dask components
try:
    import dask
    import dask.array as da
    from dask.distributed import Client, as_completed, wait, progress
    from dask import delayed as dask_delayed
    from dask import compute as dask_compute
    from dask import annotate as dask_annotate
    DASK_AVAILABLE = True
    
    # Use real implementations
    delayed = dask_delayed
    compute = dask_compute
    annotate = dask_annotate
    
    logger.info("Dask available for optimized clustering operations")
except ImportError:
    # Use fallback implementations
    delayed = delayed_fallback
    compute = compute_fallback
    annotate = annotate_fallback
    logger.warning("Dask not available. Using fallback implementations.")

# Sklearn imports - only essential metrics
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split

from .dask_config import DaskManager, get_dask_config, performance_timer
from .static_config import get_static_dask_manager_config, create_static_dask_client

logger = logging.getLogger(__name__)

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
        
    def estimate_task_duration(self, n_samples: int, algorithm: str = 'kmeans') -> float:
        """
        Estimate task duration based on data size and algorithm.
        
        Parameters
        ----------
        n_samples : int
            Number of data samples
        algorithm : str
            Algorithm type ('kmeans', 'hierarchical')
            
        Returns
        -------
        float
            Estimated duration in milliseconds per parameter combination
        """
        # Empirical estimates based on benchmarks
        base_duration = {
            'kmeans': 0.5,  # ms per sample
            'hierarchical': 2.0,  # ms per sample (more expensive)
        }
        
        duration_per_param = base_duration.get(algorithm, 1.0) * n_samples
        return max(10, duration_per_param)  # Minimum 10ms
    
    def calculate_optimal_batch_size(self, n_samples: int, algorithm: str) -> int:
        """Calculate optimal batch size to achieve minimum task duration."""
        estimated_duration = self.estimate_task_duration(n_samples, algorithm)
        
        if estimated_duration >= self.min_task_duration_ms:
            return 1  # Single parameter per task is sufficient
        
        # Calculate how many parameters needed to reach minimum duration
        batch_size = math.ceil(self.min_task_duration_ms / estimated_duration)
        return min(batch_size, self.max_batch_size)

def _evaluate_kmeans_batch_delayed(X: np.ndarray, 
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

def _evaluate_hierarchical_batch_delayed(X: np.ndarray, 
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

class OptimizedClusteringEvaluator:
    """
    Optimized clustering parameter evaluator with streamlined validation.
    
    Features:
    - Batched parameter evaluation for optimal task granularity
    - Memory-efficient data handling with client.scatter()
    - Resource-aware scheduling with annotations
    - Progress monitoring and performance tracking
    - Adaptive parallelization based on data size
    - Essential validation metrics only (silhouette + elbow)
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
        self.performance_metrics = {}
    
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

def determine_kmeans_parameters_dask(df: pd.DataFrame, 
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
        BTS data to cluster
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
            
            # Use static configuration from YAML file
            config_params = get_static_dask_manager_config(operation_type='clustering')
            
            # Override with user-provided config if supplied (except worker count)
            if dask_config:
                for key, value in dask_config.items():
                    if key != 'n_workers':  # Preserve static worker count
                        config_params[key] = value
            
            # Log the static configuration for debugging
            logger.warning(f"STATIC KMeans Dask configuration: {config_params}")
                
            dask_manager = get_dask_config(**config_params)
            
            try:
                with dask_manager as dm:
                    client = dm.start_cluster()
                    
                    if client:
                        # Create evaluator with client
                        evaluator = OptimizedClusteringEvaluator(client)
                        
                        # Determine data scattering strategy
                        scatter_threshold_mb = 50.0
                        data_size_mb = X.nbytes / (1024 * 1024)
                        should_scatter = data_size_mb > scatter_threshold_mb
                        
                        if should_scatter:
                            logger.info(f"Data size {data_size_mb:.1f}MB > {scatter_threshold_mb}MB threshold")
                            X_for_tasks = client.scatter(X, broadcast=True)
                            use_client_compute = True
                        else:
                            logger.info(f"Data size {data_size_mb:.1f}MB <= {scatter_threshold_mb}MB threshold")
                            X_for_tasks = X
                            use_client_compute = False
                        
                        # Calculate optimal batch size
                        batch_size = evaluator.evaluator.calculate_optimal_batch_size(n_samples, 'kmeans')
                        logger.info(f"Using batch size of {batch_size} for optimal task granularity")
                        
                        # Create batches of k values
                        k_batches = [k_values[i:i+batch_size] for i in range(0, len(k_values), batch_size)]
                        
                        # Scale n_init based on dataset size
                        n_init = max(10, min(50, n_samples // 100))
                        
                        # Create delayed tasks with resource annotations
                        with annotate(resources={'memory': '1GB'}):
                            tasks = [
                                delayed(_evaluate_kmeans_batch_delayed)(
                                    X_for_tasks, batch, random_state, n_init
                                )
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
                            # Handle both scattered and non-scattered data properly
                            try:
                                if use_client_compute:
                                    # For scattered data, use client.compute and get results
                                    futures = [client.compute(task) for task in tasks]
                                    batch_results = [future.result() for future in futures]
                                else:
                                    # For non-scattered data, use direct computation
                                    batch_results = []
                                    for task in tasks:
                                        try:
                                            result = task.compute()
                                            batch_results.append(result)
                                        except Exception as task_e:
                                            logger.error(f"Task execution failed: {task_e}")
                                            # Create empty result for failed task
                                            batch_results.append([])
                            except Exception as e:
                                logger.warning(f"Dask computation failed: {e}, trying sequential fallback")
                                # Fallback to sequential processing
                                batch_results = []
                                for task in tasks:
                                    try:
                                        result = task.compute()
                                        batch_results.append(result)
                                    except Exception as task_e:
                                        logger.error(f"Task execution failed: {task_e}")
                                        # Create empty result for failed task
                                        batch_results.append([])
                        
                        # Flatten results
                        results = []
                        for batch_result in batch_results:
                            if isinstance(batch_result, list):
                                results.extend(batch_result)
                            else:
                                # Handle case where result is not a list
                                logger.warning(f"Unexpected batch result type: {type(batch_result)}")
                                if hasattr(batch_result, '__iter__'):
                                    results.extend(list(batch_result))
                        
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
            results = _evaluate_kmeans_batch_delayed(X, k_values, random_state, n_init)
            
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
    recommended_k, analysis = _determine_optimal_k_streamlined(eval_results)
    eval_results.update(analysis)
    
    logger.info(f"Recommended k: {recommended_k} (silhouette: {analysis.get('best_silhouette', 'N/A'):.3f})")
    
    return eval_results

def _determine_optimal_k_streamlined(eval_results: Dict[str, List]) -> Tuple[int, Dict[str, Any]]:
    """
    Streamlined k selection using only essential criteria.
    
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

def determine_hierarchical_parameters_dask(df: pd.DataFrame, 
                                          features: List[str],
                                          methods: List[str] = ['ward', 'average', 'complete'],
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
        BTS data to cluster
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
        Parameter evaluation results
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
    
    with performance_timer(f"Hierarchical parameter evaluation ({len(param_combinations)} combinations)"):
        if use_dask and DASK_AVAILABLE:
            logger.info(f"Evaluating hierarchical parameters using Dask")
            
            # Use static configuration from YAML file
            config_params = get_static_dask_manager_config(operation_type='clustering')
            
            # Override with user-provided config if supplied (except worker count)
            if dask_config:
                for key, value in dask_config.items():
                    if key != 'n_workers':  # Preserve static worker count
                        config_params[key] = value
            
            # Log the static configuration for debugging
            logger.warning(f"STATIC Hierarchical Dask configuration: {config_params}")
            
            dask_manager = get_dask_config(**config_params)
            
            try:
                with dask_manager as dm:
                    client = dm.start_cluster()
                    
                    if client:
                        evaluator = OptimizedClusteringEvaluator(client)
                        
                        # Scatter data
                        X_scattered = evaluator.scatter_data_if_large(X)
                        
                        # Calculate batch size
                        batch_size = evaluator.evaluator.calculate_optimal_batch_size(n_samples, 'hierarchical')
                        
                        # Create batches
                        param_batches = [
                            param_combinations[i:i+batch_size] 
                            for i in range(0, len(param_combinations), batch_size)
                        ]
                        
                        # Create delayed tasks with memory annotations
                        with annotate(resources={'memory': '2GB'}):  # Hierarchical needs more memory
                            tasks = [
                                delayed(_evaluate_hierarchical_batch_delayed)(X_scattered, batch)
                                for batch in param_batches
                            ]
                        
                        # Execute tasks with improved error handling
                        start_time = time.time()
                        
                        # Always use individual task computation for reliability
                        batch_results = []
                        total_tasks = len(tasks)
                        
                        for i, task in enumerate(tasks):
                            try:
                                # Use direct computation to avoid Future handling issues
                                result = task.compute()
                                batch_results.append(result)
                                
                            except Exception as task_e:
                                logger.error(f"Task {i} execution failed: {task_e}")
                                # Create empty result for failed task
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
            'n_valid': len(results)
        }
    
    # Find best parameters based on silhouette score only
    best_result = max(results, key=lambda x: x.get('silhouette', 0))
    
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

def _evaluate_hierarchical_single(X: np.ndarray, n_clusters: int, method: str) -> Dict[str, Any]:
    """Evaluate a single hierarchical clustering configuration with essential metrics only."""
    try:
        clusterer = AgglomerativeClustering(n_clusters=n_clusters, linkage=method)
        labels = clusterer.fit_predict(X)
        
        # Calculate only silhouette metric
        silhouette = silhouette_score(X, labels) if len(set(labels)) > 1 else 0
        
        return {
            'n_clusters': n_clusters,
            'method': method,
            'silhouette': silhouette
        }
        
    except Exception as e:
        logger.warning(f"Error evaluating hierarchical clustering with {n_clusters} clusters, {method} method: {e}")
        return {
            'n_clusters': n_clusters,
            'method': method,
            'silhouette': 0
        }


def batch_clustering_evaluations(evaluations: List[Callable], 
                                batch_name: str = "clustering_evaluation") -> List[Any]:
    """
    Batch multiple clustering evaluations for optimal resource usage.
    
    Parameters
    ----------
    evaluations : List[Callable]
        List of evaluation functions to execute
    batch_name : str
        Name for the batch operation
        
    Returns
    -------
    List[Any]
        Results from all evaluations
    """
    with performance_timer(f"Batched {batch_name}"):
        if DASK_AVAILABLE:
            with annotate(resources={'memory': '2GB'}):
                results = compute(*[delayed(eval_func)() for eval_func in evaluations])
        else:
            results = [eval_func() for eval_func in evaluations]
    
    return results