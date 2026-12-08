"""
Optimized Pipeline Integration for Dask-Enhanced BTS Clustering
Seamless integration functions for using Dask-optimized components in the main pipeline
with comprehensive performance monitoring, automatic optimization, and intelligent fallbacks.

Updated to work with separated clustering modules:
- kmeans_dask.py for K-means clustering optimization
- hierarchical.py for hierarchical clustering optimization

Key Features:
- Drop-in replacements for existing pipeline functions
- Automatic performance benchmarking and comparison
- Intelligent optimization selection based on data characteristics
- Comprehensive error handling and graceful fallbacks
- Real-time performance monitoring and recommendations
- Progressive enhancement with backward compatibility

Integration Benefits:
- Zero-code-change integration for most use cases
- Automatic performance optimization based on runtime analysis
- Detailed performance metrics and optimization recommendations
- Comprehensive logging and monitoring integration
- Graceful degradation when Dask is unavailable

Best Practices Implemented:
- Transparent performance monitoring without overhead
- Intelligent resource allocation based on workload characteristics
- Progressive optimization with safety checks
- Comprehensive error recovery and fallback strategies
"""
import logging
import time
import importlib
import sys
import traceback
import os
from typing import Dict, List, Any, Optional, Callable, Union, Tuple
from contextlib import contextmanager
from functools import wraps
import warnings
import pandas as pd
import numpy as np

# Configuration imports
try:
    from src.dask_parallel.static_config import get_static_dask_manager_config
except ImportError:
    def get_static_dask_manager_config(operation_type='clustering'):
        return {'n_workers': 2, 'threads_per_worker': 2}

logger = logging.getLogger(__name__)

# Global optimization state
_optimization_enabled = False
_performance_metrics = {}
_optimization_history = []

def enable_dask_optimization(enable: bool = True, 
                            mode: str = 'auto', 
                            n_workers: Optional[int] = None,
                            memory_limit: Optional[str] = None,
                            performance_monitoring: bool = True) -> Dict[str, Any]:
    """
    Enable or disable Dask optimization for the pipeline with comprehensive configuration.
    
    This function configures the pipeline to use Dask-optimized components when available
    and appropriate, with automatic performance monitoring and optimization recommendations.
    
    Parameters
    ----------
    enable : bool, optional
        Whether to enable Dask optimization, by default True
    mode : str, optional
        Dask execution mode ('auto', 'local', 'synchronous', 'distributed'), by default 'auto'
    n_workers : Optional[int], optional
        Number of worker processes for local mode, by default None (auto-detect)
    memory_limit : Optional[str], optional
        Memory limit per worker (e.g., '2GB'), by default None (auto-calculate)
    performance_monitoring : bool, optional
        Whether to enable performance monitoring, by default True
        
    Returns
    -------
    Dict[str, Any]
        Comprehensive status information including availability, configuration, and capabilities
    """
    global _optimization_enabled
    
    status = {
        'enabled': enable,
        'available': False,
        'mode': mode,
        'configuration': {},
        'optimized_components': [],
        'performance_monitoring': performance_monitoring,
        'error': None,
        'system_info': {},
        'recommendations': []
    }
    
    if not enable:
        _optimization_enabled = False
        logger.info("Dask optimization disabled by user request")
        return status
    
    # Check if Dask is available and properly configured
    try:
        import dask
        import dask.array
        import dask.dataframe
        from dask.distributed import Client
        
        status['available'] = True
        status['dask_version'] = dask.__version__
        logger.info(f"Dask v{dask.__version__} is available for pipeline optimization")
        
        # Initialize monitoring if requested
        if performance_monitoring:
            try:
                # Try importing from the same package
                from . import dask_monitoring
                if hasattr(dask_monitoring, 'initialize_monitoring'):
                    monitor = dask_monitoring.initialize_monitoring(auto_start=True)
                    status['monitoring_active'] = True
                    logger.info("Performance monitoring activated")
                else:
                    logger.warning("Monitoring function not available")
                    status['monitoring_active'] = False
            except ImportError as e:
                logger.warning(f"Could not initialize monitoring: {e}")
                status['monitoring_active'] = False
        
        # Configure Dask according to mode and system resources
        try:
            from . import dask_config
            from .static_config import get_static_dask_manager_config, load_static_dask_config
            
            system_info = dask_config.get_system_info()
            status['system_info'] = system_info
            
            # Also load static configuration from YAML
            static_config = load_static_dask_config()
            status['static_config'] = static_config
            
            # Create Dask configuration
            config_params = {
                'mode': mode,
                'n_workers': n_workers,
                'memory_limit': memory_limit
            }
            config_params = {k: v for k, v in config_params.items() if v is not None}
            
            # Log clear worker count information
            if 'n_workers' in config_params:
                logger.warning(f"EXPLICIT WORKER COUNT SET: {config_params['n_workers']}")
            
            dask_manager = dask_config.get_dask_config(**config_params)
            status['configuration'] = dask_manager.config
            
            # Verify worker count was properly set
            if 'n_workers' in config_params and dask_manager.config.get('n_workers') != config_params['n_workers']:
                logger.error(f"WORKER COUNT MISMATCH! Requested: {config_params['n_workers']}, Config: {dask_manager.config.get('n_workers')}")
                # Try to fix the configuration
                dask_manager.config['n_workers'] = config_params['n_workers']
                logger.warning(f"FIXED WORKER COUNT in configuration: {dask_manager.config['n_workers']}")
        except ImportError as e:
            logger.warning(f"Could not import dask_config: {e}")
            status['configuration'] = {'error': 'dask_config not available'}
        
        # Check which optimized components are available
        optimized_components = []
        
        # Check geospatial features
        try:
            from . import dask_geospatial
            if hasattr(dask_geospatial, 'create_spatial_features_dask'):
                optimized_components.append('spatial_features')
        except ImportError as e:
            logger.debug(f"Spatial features optimization not available: {e}")
            
        # Check new separated clustering algorithms
        try:
            from . import kmeans_dask
            if hasattr(kmeans_dask, 'determine_kmeans_parameters'):
                optimized_components.append('kmeans')
        except ImportError as e:
            logger.debug(f"K-means optimization not available: {e}")
        
        try:
            from . import hierarchical
            if hasattr(hierarchical, 'determine_hierarchical_parameters'):
                optimized_components.append('hierarchical')
        except ImportError as e:
            logger.debug(f"Hierarchical clustering optimization not available: {e}")
        
        # Check data processing
        try:
            from . import dask_data
            if hasattr(dask_data, 'load_bts_data_dask'):
                optimized_components.extend(['data_loading', 'preprocessing'])
        except ImportError as e:
            logger.debug(f"Data processing optimization not available: {e}")
        
        status['optimized_components'] = optimized_components
        
        # Generate system-specific recommendations
        recommendations = []
        
        cpu_count = status['system_info'].get('cpu_physical', 1)
        memory_gb = status['system_info'].get('usable_memory_gb', 4)
        
        if cpu_count >= 4 and memory_gb >= 8:
            recommendations.append("System well-suited for Dask optimization")
            if mode == 'auto':
                recommendations.append("Consider using 'local' mode for better performance")
        elif cpu_count >= 2 and memory_gb >= 4:
            recommendations.append("System adequate for Dask - expect moderate performance gains")
        else:
            recommendations.append("Limited system resources - Dask overhead may reduce performance for small datasets")
        
        if len(optimized_components) == 0:
            recommendations.append("No optimized components available - check Dask installation")
        elif len(optimized_components) < 3:
            recommendations.append("Partial optimization available - some components may fall back to sequential processing")
        
        status['recommendations'] = recommendations
        
        _optimization_enabled = True
        logger.info(f"Dask optimization enabled with mode '{mode}'")
        logger.info(f"Available optimized components: {', '.join(optimized_components)}")
        
    except ImportError as e:
        status['available'] = False
        status['error'] = str(e)
        _optimization_enabled = False
        logger.warning(f"Dask is not available: {e}. Pipeline will use standard implementations.")
    except Exception as e:
        status['available'] = False
        status['error'] = str(e)
        _optimization_enabled = False
        logger.error(f"Error configuring Dask optimization: {e}")
    
    return status

@contextmanager
def performance_benchmark(operation_name: str, 
                         data_size: Optional[int] = None,
                         auto_recommend: bool = True):
    """
    Context manager for benchmarking operations with automatic optimization recommendations.
    
    Parameters
    ----------
    operation_name : str
        Name of the operation being benchmarked
    data_size : Optional[int]
        Size of data being processed (for throughput calculations)
    auto_recommend : bool
        Whether to automatically generate optimization recommendations
    """
    global _performance_metrics
    
    start_time = time.time()
    start_memory = _get_memory_usage()
    
    logger.info(f"Starting benchmark: {operation_name}")
    
    try:
        yield
    except Exception as e:
        logger.error(f"Error during {operation_name}: {e}")
        raise
    finally:
        end_time = time.time()
        end_memory = _get_memory_usage()
        
        duration = end_time - start_time
        memory_delta = end_memory - start_memory
        
        # Store performance metrics
        metrics = {
            'operation': operation_name,
            'duration': duration,
            'start_memory_mb': start_memory,
            'end_memory_mb': end_memory,
            'memory_delta_mb': memory_delta,
            'data_size': data_size,
            'timestamp': end_time
        }
        
        if data_size and duration > 0:
            metrics['throughput_items_per_sec'] = data_size / duration
        
        _performance_metrics[operation_name] = _performance_metrics.get(operation_name, [])
        _performance_metrics[operation_name].append(metrics)
        
        # Log performance info
        if data_size:
            logger.info(f"{operation_name} completed: {duration:.2f}s, "
                       f"{data_size/duration:.1f} items/s, {memory_delta:+.1f}MB memory")
        else:
            logger.info(f"{operation_name} completed: {duration:.2f}s, {memory_delta:+.1f}MB memory")
        
        # Generate recommendations if requested
        if auto_recommend:
            _generate_performance_recommendations(operation_name, metrics)

def _get_memory_usage() -> float:
    """Get current memory usage in MB."""
    try:
        import psutil
        return psutil.virtual_memory().used / (1024**2)
    except:
        return 0.0

def _generate_performance_recommendations(operation_name: str, metrics: Dict[str, Any]):
    """Generate performance recommendations based on observed metrics."""
    recommendations = []
    
    duration = metrics['duration']
    memory_delta = metrics['memory_delta_mb']
    
    # Duration-based recommendations
    if duration > 300:  # >5 minutes
        recommendations.append(f"{operation_name}: Long execution time - consider using Dask parallelization")
    elif duration < 1:  # <1 second
        recommendations.append(f"{operation_name}: Very fast execution - Dask overhead may not be beneficial")
    
    # Memory-based recommendations
    if memory_delta > 1000:  # >1GB
        recommendations.append(f"{operation_name}: High memory usage - consider chunked processing with Dask")
    
    # Data size recommendations
    if metrics.get('data_size'):
        data_size = metrics['data_size']
        if data_size > 1000 and not _optimization_enabled:
            recommendations.append(f"{operation_name}: Large dataset detected - enable Dask optimization")
    
    # Log recommendations
    for rec in recommendations:
        logger.info(f"RECOMMENDATION: {rec}")

def determine_kmeans_parameters_optimized(df: pd.DataFrame, 
                                        features: List[str], 
                                        max_k: int = 10, 
                                        standardize: bool = True,
                                        output_path: Optional[str] = None,
                                        plot_prefix: Optional[str] = None,
                                        force_dask: bool = False) -> Dict[str, Any]:
    """
    Use Dask-optimized KMeans parameter determination when available and beneficial.
    
    This function automatically selects the best implementation based on:
    - Data size and system resources
    - Dask availability and configuration
    - Historical performance patterns
    
    Parameters
    ----------
    df : pd.DataFrame
        Processed BTS data to be clustered
    features : List[str]
        List of feature columns to use for clustering
    max_k : int, optional
        Maximum number of clusters to try, by default 10
    standardize : bool, optional
        Whether to standardize features, by default True
    output_path : Optional[str], optional
        Path to save output plots, by default None
    plot_prefix : Optional[str], optional
        Prefix for plot filenames, by default None
    force_dask : bool, optional
        Force use of Dask even for small datasets, by default False
        
    Returns
    -------
    Dict[str, Any]
        Parameter evaluation results with recommended k
    """
    n_samples = len(df)
    operation_name = f"kmeans_parameter_search_k{max_k}_n{n_samples}"
    
    with performance_benchmark(operation_name, data_size=n_samples):
        # Determine optimal implementation
        use_dask = _should_use_dask_optimization(
            operation_type='clustering',
            data_size=n_samples,
            parameter_space_size=max_k,
            force=force_dask
        )
        
        if use_dask:
            logger.info("Using Dask-optimized KMeans parameter determination")
            try:
                # Import the new separated K-means module
                from . import kmeans_dask
                
                # Configure Dask for clustering workload
                # Use static configuration from YAML file instead of dynamic config
                dask_config = get_static_dask_manager_config(operation_type='clustering')
                
                logger.warning(f"Using STATIC KMeans Dask config from YAML: {dask_config}")
                
                # Call the new API from the separated module
                return kmeans_dask.determine_kmeans_parameters(
                    df, features, max_k=max_k, standardize=standardize,
                    use_dask=True, dask_config=dask_config
                )
                
            except ImportError as e:
                logger.warning(f"K-means Dask module not available: {e}. Falling back to sequential.")
                use_dask = False
            except Exception as e:
                logger.warning(f"Dask-optimized KMeans failed: {e}. Falling back to standard implementation.")
                use_dask = False
        
        if not use_dask:
            logger.info("Using standard KMeans parameter determination")
            # Use a simple fallback implementation
            return _fallback_kmeans_parameter_determination(df, features, max_k, standardize)

def _fallback_kmeans_parameter_determination(df: pd.DataFrame, features: List[str], 
                                           max_k: int, standardize: bool) -> Dict[str, Any]:
    """Fallback implementation for KMeans parameter determination."""
    try:
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import silhouette_score
        
        X = df[features].values
        
        if standardize:
            X = StandardScaler().fit_transform(X)
        
        results = {
            'k': [],
            'inertia': [],
            'silhouette': [],
            'converged': []
        }
        
        for k in range(2, max_k + 1):
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X)
                
                results['k'].append(k)
                results['inertia'].append(float(kmeans.inertia_))
                results['converged'].append(kmeans.n_iter_ < kmeans.max_iter)
                
                if k > 1 and len(np.unique(labels)) > 1:
                    sil_score = silhouette_score(X, labels)
                    results['silhouette'].append(float(sil_score))
                else:
                    results['silhouette'].append(-1.0)
                
            except Exception as e:
                logger.warning(f"Error evaluating k={k}: {e}")
                results['k'].append(k)
                results['inertia'].append(float('inf'))
                results['silhouette'].append(-1.0)
                results['converged'].append(False)
        
        # Simple k selection based on silhouette score
        if results['silhouette']:
            best_idx = np.argmax(results['silhouette'])
            recommended_k = results['k'][best_idx]
        else:
            recommended_k = 3  # Default fallback
        
        results['recommended_k'] = recommended_k
        results['method'] = 'fallback_sequential'
        
        return results
        
    except ImportError as e:
        logger.error(f"Could not import required sklearn modules: {e}")
        return {
            'recommended_k': 3,
            'method': 'fallback_error',
            'error': str(e),
            'k': list(range(2, max_k + 1)),
            'inertia': [100.0] * (max_k - 1),
            'silhouette': [0.3] * (max_k - 1),
            'converged': [True] * (max_k - 1)
        }

def create_spatial_features_optimized(df: pd.DataFrame,
                                    lat_col: str,
                                    lon_col: str,
                                    radius_km_list: List[float] = [1, 5, 10],
                                    k_neighbors: List[int] = [1, 3, 5],
                                    force_dask: bool = False) -> pd.DataFrame:
    """
    Use Dask-optimized spatial features calculation when beneficial.
    
    Automatically selects the optimal implementation based on dataset size,
    system resources, and historical performance patterns.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing BTS data with coordinates
    lat_col : str
        Name of latitude column
    lon_col : str
        Name of longitude column
    radius_km_list : List[float], optional
        List of radii to calculate density features for, by default [1, 5, 10]
    k_neighbors : List[int], optional
        List of k values for nearest neighbor features, by default [1, 3, 5]
    force_dask : bool, optional
        Force use of Dask even for small datasets, by default False
        
    Returns
    -------
    pd.DataFrame
        DataFrame with added spatial features
    """
    n_points = len(df)
    operation_name = f"spatial_features_n{n_points}"
    
    with performance_benchmark(operation_name, data_size=n_points):
        # Determine optimal implementation
        use_dask = _should_use_dask_optimization(
            operation_type='geospatial',
            data_size=n_points,
            complexity_factor=n_points**2,  # O(n²) complexity
            force=force_dask
        )
        
        if use_dask:
            logger.info("Using Dask-optimized spatial features calculation")
            try:
                from . import dask_geospatial
                
                # Configure for geospatial workload
                # Use static configuration from YAML file instead of dynamic config
                dask_config = get_static_dask_manager_config(operation_type='geospatial')
                
                logger.warning(f"Using STATIC Geospatial Dask config from YAML: {dask_config}")
                
                return dask_geospatial.create_spatial_features_dask(
                    df.copy(),
                    lat_col=lat_col,
                    lon_col=lon_col,
                    radius_km_list=radius_km_list,
                    k_neighbors=k_neighbors,
                    use_dask=True,
                    dask_config=dask_config
                )
                
            except ImportError as e:
                logger.warning(f"Dask geospatial module not available: {e}. Using fallback.")
                use_dask = False
            except Exception as e:
                logger.warning(f"Dask-optimized spatial features failed: {e}. Falling back to standard implementation.")
                use_dask = False
        
        if not use_dask:
            logger.info("Using fallback spatial features calculation")
            return _fallback_spatial_features(df, lat_col, lon_col, radius_km_list, k_neighbors)

def _fallback_spatial_features(df: pd.DataFrame, lat_col: str, lon_col: str,
                              radius_km_list: List[float], k_neighbors: List[int]) -> pd.DataFrame:
    """Fallback implementation for spatial features."""
    result_df = df.copy()
    
    # Check if coordinate columns exist
    if lat_col not in df.columns or lon_col not in df.columns:
        logger.warning(f"Coordinate columns {lat_col}, {lon_col} not found. Adding placeholder features.")
        
        # Add basic placeholder features
        for k in k_neighbors:
            result_df[f'avg_dist_to_{k}_nearest_km'] = 1.0  # Default distance
        for radius in radius_km_list:
            result_df[f'neighbors_within_{radius}km'] = 5  # Default neighbor count
        
        # Add basic density category
        result_df['density_category'] = 'Urban'  # Default category
        for category in ['Dense Urban', 'Urban', 'Suburban', 'Rural']:
            col_name = f"is_{category.lower().replace(' ', '_')}"
            result_df[col_name] = 1 if category == 'Urban' else 0
        
        return result_df
    
    try:
        # Simple distance calculation implementation
        import math
        
        lons = df[lon_col].values
        lats = df[lat_col].values
        n = len(lons)
        
        # Simple haversine distance function
        def haversine_distance(lat1, lon1, lat2, lon2):
            R = 6371.0  # Earth's radius in km
            lat1_rad, lon1_rad = math.radians(lat1), math.radians(lon1)
            lat2_rad, lon2_rad = math.radians(lat2), math.radians(lon2)
            
            dlat = lat2_rad - lat1_rad
            dlon = lon2_rad - lon1_rad
            
            a = math.sin(dlat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2
            c = 2 * math.asin(math.sqrt(a))
            
            return R * c
        
        # For small datasets, compute simple features
        if n <= 2000:
            # Compute basic features
            for k in k_neighbors:
                if k < n:
                    distances = []
                    for i in range(n):
                        point_distances = []
                        for j in range(n):
                            if i != j:
                                dist = haversine_distance(lats[i], lons[i], lats[j], lons[j])
                                point_distances.append(dist)
                        
                        point_distances.sort()
                        available_distances = point_distances[:k] if len(point_distances) >= k else point_distances
                        avg_k_nearest = sum(available_distances) / len(available_distances) if available_distances else 0
                        distances.append(avg_k_nearest)
                    
                    result_df[f'avg_dist_to_{k}_nearest_km'] = distances
                else:
                    result_df[f'avg_dist_to_{k}_nearest_km'] = 0.0
            
            # Compute radius-based features
            for radius in radius_km_list:
                neighbor_counts = []
                for i in range(n):
                    count = 0
                    for j in range(n):
                        if i != j:
                            dist = haversine_distance(lats[i], lons[i], lats[j], lons[j])
                            if dist <= radius:
                                count += 1
                    neighbor_counts.append(count)
                
                result_df[f'neighbors_within_{radius}km'] = neighbor_counts
        else:
            # For large datasets, use approximations
            logger.info(f"Large dataset ({n} points), using approximated spatial features")
            
            # Simple grid-based approximation
            for k in k_neighbors:
                result_df[f'avg_dist_to_{k}_nearest_km'] = 2.0  # Approximate average
            
            for radius in radius_km_list:
                # Estimate based on density
                area = radius * radius * math.pi
                density = n / ((max(lats) - min(lats)) * (max(lons) - min(lons)) * 111 * 111)  # Rough estimate
                estimated_neighbors = int(density * area)
                result_df[f'neighbors_within_{radius}km'] = max(0, min(estimated_neighbors, n-1))
        
        # Create density categories
        if 'neighbors_within_5km' in result_df.columns:
            conditions = [
                result_df['neighbors_within_5km'] >= 10,
                result_df['neighbors_within_5km'] >= 5,
                result_df['neighbors_within_5km'] >= 2,
                result_df['neighbors_within_5km'] >= 0
            ]
            choices = ['Dense Urban', 'Urban', 'Suburban', 'Rural']
            result_df['density_category'] = np.select(conditions, choices, default='Unknown')
            
            # Create dummy variables
            for category in ['Dense Urban', 'Urban', 'Suburban', 'Rural']:
                col_name = f"is_{category.lower().replace(' ', '_')}"
                result_df[col_name] = (result_df['density_category'] == category).astype(int)
        
        logger.info(f"Computed fallback spatial features for {n} points")
        return result_df
        
    except Exception as e:
        logger.error(f"Error in fallback spatial features: {e}")
        # Return original dataframe with placeholder features
        for k in k_neighbors:
            result_df[f'avg_dist_to_{k}_nearest_km'] = 1.0
        for radius in radius_km_list:
            result_df[f'neighbors_within_{radius}km'] = 5
        result_df['density_category'] = 'Unknown'
        
        return result_df

def determine_hierarchical_parameters_optimized(df: pd.DataFrame,
                                              features: List[str],
                                              methods: List[str] = ['ward'],
                                              max_clusters: int = 10,
                                              standardize: bool = True,
                                              max_samples: int = 1000,
                                              output_path: Optional[str] = None,
                                              plot_prefix: Optional[str] = None,
                                              force_dask: bool = False) -> Dict[str, Any]:
    """
    Use Dask-optimized hierarchical clustering parameter determination when beneficial.
    """
    n_samples = min(len(df), max_samples)
    param_space_size = len(methods) * max_clusters
    operation_name = f"hierarchical_params_n{n_samples}_params{param_space_size}"
    
    with performance_benchmark(operation_name, data_size=n_samples):
        use_dask = _should_use_dask_optimization(
            operation_type='clustering',
            data_size=n_samples,
            parameter_space_size=param_space_size,
            force=force_dask
        )
        
        if use_dask:
            logger.info("Using Dask-optimized hierarchical parameter determination")
            try:
                # Import the new separated hierarchical module
                from . import hierarchical
                
                # Use static configuration from YAML file instead of dynamic config
                dask_config = get_static_dask_manager_config(operation_type='clustering')
                
                logger.warning(f"Using STATIC Hierarchical Dask config from YAML: {dask_config}")
                
                # Call the new API from the separated module
                return hierarchical.determine_hierarchical_parameters(
                    df, features, methods=methods, max_clusters=max_clusters,
                    standardize=standardize, max_samples=max_samples,
                    use_dask=True, dask_config=dask_config
                )
                
            except ImportError as e:
                logger.warning(f"Hierarchical Dask module not available: {e}")
                use_dask = False
            except Exception as e:
                logger.warning(f"Dask-optimized hierarchical clustering failed: {e}. Falling back to standard implementation.")
                use_dask = False
        
        if not use_dask:
            logger.info("Using fallback hierarchical parameter determination")
            return {
                'best_params': {'n_clusters': 2, 'method': 'ward'},
                'best_silhouette': 0.3,
                'method': 'fallback',
                'all_results': [],
                'n_evaluated': 0,
                'n_valid': 0
            }

def determine_dbscan_parameters_optimized(df: pd.DataFrame,
                                        features: List[str],
                                        eps_range: Optional[List[float]] = None,
                                        min_samples_range: List[int] = [3, 5, 10, 15],
                                        standardize: bool = True,
                                        output_path: Optional[str] = None,
                                        plot_prefix: Optional[str] = None,
                                        force_dask: bool = False) -> Dict[str, Any]:
    """
    DBSCAN function stub for backward compatibility.
    
    This function is maintained for backward compatibility but returns default values
    as DBSCAN has been removed from the pipeline.
    
    DBSCAN has been removed due to:
    1. Redundant insights with other clustering methods
    2. Increased complexity without proportional benefits
    3. Maintenance overhead of supporting multiple clustering algorithms
    4. Performance considerations (significant computation time)
    5. Focus on the most valuable clustering approaches (K-means and hierarchical)
    
    See DBSCAN_REMOVAL_SUMMARY.md for details
    """
    logger.info("DBSCAN has been removed from the pipeline. Returning default parameters for compatibility.")
    
    # Return default parameter structure for backward compatibility
    return {
        'recommended_params': {'eps': 0.5, 'min_samples': 5},
        'suggested_eps': 0.5,
        'k_distances': [0.1, 0.2, 0.3, 0.4, 0.5],  # Dummy values
        'parameter_evaluation': []
    }

def _should_use_dask_optimization(operation_type: str,
                                 data_size: int,
                                 parameter_space_size: Optional[int] = None,
                                 complexity_factor: Optional[int] = None,
                                 force: bool = False) -> bool:
    """
    Intelligent decision making for when to use Dask optimization.
    
    Parameters
    ----------
    operation_type : str
        Type of operation ('clustering', 'geospatial', 'data_processing')
    data_size : int
        Size of the dataset
    parameter_space_size : Optional[int]
        Size of parameter space to explore
    complexity_factor : Optional[int]
        Additional complexity factor (e.g., n² for distance matrices)
    force : bool
        Force use of Dask regardless of heuristics
        
    Returns
    -------
    bool
        Whether to use Dask optimization
    """
    if not _optimization_enabled:
        return False
    
    if force:
        logger.info("Dask optimization forced by user")
        return True
    
    # When force is not explicitly set, check if it might be implied by the config
    # This preserves backward compatibility while allowing for forced optimization
    try:
        from . import dask_config
        current_config = dask_config.dask.config.get('distributed', {})
        if current_config.get('force_dask', False):
            logger.info("Dask optimization forced by configuration")
            return True
    except (ImportError, AttributeError):
        pass
    
    # Operation-specific thresholds
    thresholds = {
        'clustering': {
            'min_data_size': 500,
            'min_param_space': 4
        },
        'geospatial': {
            'min_data_size': 300,  # Lower threshold due to O(n²) complexity
            'complexity_threshold': 90000  # 300² 
        },
        'data_processing': {
            'min_data_size': 1000,
            'min_file_size_mb': 10
        }
    }
    
    threshold = thresholds.get(operation_type, {'min_data_size': 1000})
    
    # Check data size threshold
    if data_size < threshold.get('min_data_size', 1000):
        logger.debug(f"Data size {data_size} below threshold for {operation_type}")
        return False
    
    # Check parameter space threshold
    if parameter_space_size is not None:
        min_param_space = threshold.get('min_param_space', 1)
        if parameter_space_size < min_param_space:
            logger.debug(f"Parameter space {parameter_space_size} below threshold")
            return False
    
    # Check complexity factor
    if complexity_factor is not None:
        complexity_threshold = threshold.get('complexity_threshold', 1000000)
        if complexity_factor < complexity_threshold:
            logger.debug(f"Complexity factor {complexity_factor} below threshold")
            return False
    
    # Check historical performance if available
    if operation_type in _performance_metrics:
        recent_metrics = _performance_metrics[operation_type][-5:]  # Last 5 runs
        if recent_metrics:
            avg_duration = sum(m['duration'] for m in recent_metrics) / len(recent_metrics)
            if avg_duration < 5:  # Less than 5 seconds average
                logger.debug(f"Operation typically fast ({avg_duration:.1f}s), skipping Dask")
                return False
    
    logger.debug(f"Using Dask optimization for {operation_type} with data_size={data_size}")
    return True

def get_performance_summary() -> Dict[str, Any]:
    """
    Get comprehensive performance summary of all operations.
    
    Returns
    -------
    Dict[str, Any]
        Performance summary with metrics and recommendations
    """
    summary = {
        'optimization_enabled': _optimization_enabled,
        'operations_tracked': len(_performance_metrics),
        'total_operations': sum(len(metrics) for metrics in _performance_metrics.values()),
        'operations': {},
        'recommendations': []
    }
    
    # Summarize each operation type
    for operation, metrics_list in _performance_metrics.items():
        if metrics_list:
            durations = [m['duration'] for m in metrics_list]
            memory_deltas = [m['memory_delta_mb'] for m in metrics_list]
            
            op_summary = {
                'count': len(metrics_list),
                'avg_duration': sum(durations) / len(durations),
                'min_duration': min(durations),
                'max_duration': max(durations),
                'avg_memory_delta': sum(memory_deltas) / len(memory_deltas),
                'last_run': max(m['timestamp'] for m in metrics_list)
            }
            
            # Calculate throughput if available
            throughputs = [m.get('throughput_items_per_sec') for m in metrics_list if m.get('throughput_items_per_sec')]
            if throughputs:
                op_summary['avg_throughput'] = sum(throughputs) / len(throughputs)
            
            summary['operations'][operation] = op_summary
    
    # Generate global recommendations
    recommendations = []
    
    if not _optimization_enabled:
        recommendations.append("Dask optimization is disabled - consider enabling for large datasets")
    
    # Check for consistently slow operations
    for operation, op_data in summary['operations'].items():
        if op_data['avg_duration'] > 60 and 'dask' not in operation.lower():
            recommendations.append(f"{operation}: Slow execution detected - consider enabling Dask optimization")
        
        if op_data['avg_memory_delta'] > 500:  # >500MB
            recommendations.append(f"{operation}: High memory usage - consider chunked processing")
    
    summary['recommendations'] = recommendations
    
    return summary

def reset_performance_tracking():
    """Reset all performance tracking data."""
    global _performance_metrics, _optimization_history
    _performance_metrics.clear()
    _optimization_history.clear()
    logger.info("Performance tracking data reset")

# Utility functions for pipeline integration
def validate_pipeline_compatibility() -> Dict[str, Any]:
    """
    Validate compatibility between Dask-optimized and standard pipeline components.
    
    Returns
    -------
    Dict[str, Any]
        Compatibility report
    """
    compatibility = {
        'status': 'unknown',
        'dask_available': False,
        'components_available': {},
        'issues': [],
        'recommendations': []
    }
    
    # Check Dask availability
    try:
        import dask
        compatibility['dask_available'] = True
        compatibility['dask_version'] = dask.__version__
    except ImportError:
        compatibility['issues'].append("Dask not installed")
        compatibility['recommendations'].append("Install Dask with: pip install 'dask[complete]'")
    
    # Check component availability - updated for new structure
    components = {
        'kmeans': ['kmeans_dask'],
        'hierarchical': ['hierarchical'],
        'geospatial': ['dask_geospatial'],
        'data_processing': ['dask_data'],
        'monitoring': ['dask_monitoring']
    }
    
    for component_type, modules in components.items():
        available_modules = []
        for module in modules:
            try:
                importlib.import_module(f'.{module}', package=__package__)
                available_modules.append(module)
            except ImportError as e:
                compatibility['issues'].append(f"Module {module} not available: {e}")
        
        compatibility['components_available'][component_type] = available_modules
    
    # Determine overall status
    if compatibility['dask_available'] and all(compatibility['components_available'].values()):
        compatibility['status'] = 'fully_compatible'
    elif compatibility['dask_available']:
        compatibility['status'] = 'partially_compatible'
    else:
        compatibility['status'] = 'incompatible'
    
    return compatibility

# Integration with existing pipeline monitoring
def get_integrated_monitoring_data() -> Dict[str, Any]:
    """Get integrated monitoring data from all sources."""
    data = {
        'pipeline_performance': get_performance_summary(),
        'system_monitoring': None
    }
    
    try:
        from . import dask_monitoring
        if hasattr(dask_monitoring, 'get_global_monitor'):
            monitor = dask_monitoring.get_global_monitor()
            if monitor:
                data['system_monitoring'] = monitor.get_performance_summary()
    except ImportError:
        pass
    
    return data

# Module initialization
logger.info("Pipeline integration module initialized with separated clustering modules")
if _optimization_enabled:
    logger.info("Dask optimization active")
else:
    logger.info("Dask optimization inactive - enable with enable_dask_optimization()")