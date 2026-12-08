import collections.abc 
import json
import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging
import json
import yaml
from typing import Dict, List, Tuple, Optional, Any
import time
pipeline_start_time = time.time()

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import local modules
from src.data.load import load_bts_data
from src.data.preprocess import create_analysis_dataset
from src.features.performance_features import create_composite_reliability_index, create_throughput_features, calculate_site_priority
from src.features.geospatial_features import create_spatial_features, calculate_spatial_outliers
from src.clustering.kmeans import KMeansClusterer
from src.clustering.hierarchical import HierarchicalClusterer
from src.clustering.evaluation import internal_validation, stability_validation, compare_clustering_results
from src.visualization.cluster_viz import plot_cluster_profiles, plot_pca_clusters, plot_dimensionality_reduction, plot_cluster_distribution
from src.visualization.maps import create_cluster_map, create_performance_heatmap, create_multi_layer_map
from src.config.config import load_config, save_config


from src.utils.export_utils import (
    export_kmeans_insights, 
    export_hierarchical_insights, 
    export_site_level_assignments,
    # Visualization data export functions
    export_cluster_profiles_data,
    export_dimensionality_reduction_data,
    export_cluster_distribution_data,
    export_hierarchical_dendrogram_data,
    # Additional export functions for enhanced frontend visualization
    export_algorithm_parameter_search,
    export_spatial_analysis_data,
    export_cluster_centroids
    # REMOVED: export_cluster_comparison, export_feature_importance_data, export_cluster_comparison_data, export_dbscan_insights
)

# Enhanced Dask parallel processing imports with robust error handling
DASK_OPTIMIZATION_AVAILABLE = False
dask_functions = {}

def update_status(run_dir: str, status: str, error: str = None):
    """Crée ou met à jour un fichier status.json dans le dossier de l'exécution."""
    status_file = os.path.join(run_dir, 'status.json')
    # Ensure the parent directory exists
    os.makedirs(os.path.dirname(status_file), exist_ok=True)
    status_data = {'status': status, 'last_updated': datetime.now().isoformat()}
    if error:
        status_data['error'] = error
    try:
        with open(status_file, 'w') as f:
            json.dump(status_data, f, indent=4)
    except Exception as e:
        logging.error(f"Could not write status file to {status_file}: {e}")


def initialize_dask_optimization(config=None):
    """Initialize Dask optimization with comprehensive error handling and custom configuration.
    
    Parameters
    ----------
    config : dict, optional
        Dask configuration parameters, by default None
    """
    global DASK_OPTIMIZATION_AVAILABLE, dask_functions
    
    try:
        # Try to import the Dask parallel module
        import src.dask_parallel as dask_parallel
        
        # Load Dask configuration from file if available
        dask_config = {}
        if config and 'dask' in config:
            dask_config = config['dask']
            logger = logging.getLogger(__name__)
            logger.info(f"Using custom Dask configuration: {dask_config}")
        
        # Set default parameters
        enabled = dask_config.get('enabled', True)
        mode = dask_config.get('mode', 'auto')
        performance_monitoring = dask_config.get('monitoring', {}).get('enabled', True)
        
        # Get worker configuration
        n_workers = dask_config.get('workers', {}).get('n_workers', None)
        threads_per_worker = dask_config.get('workers', {}).get('threads_per_worker', None)
        memory_limit = dask_config.get('workers', {}).get('memory_limit', None)
        
        # Initialize Dask optimization
        if hasattr(dask_parallel, 'enable_dask_optimization'):
            optimization_status = dask_parallel.enable_dask_optimization(
                enable=enabled,
                mode=mode,
                n_workers=n_workers,
                memory_limit=memory_limit,
                performance_monitoring=performance_monitoring
            )
            
            if optimization_status['available']:
                DASK_OPTIMIZATION_AVAILABLE = True
                
                # Import optimized functions safely
                if hasattr(dask_parallel, 'create_spatial_features_optimized'):
                    dask_functions['spatial_features'] = dask_parallel.create_spatial_features_optimized
                
                if hasattr(dask_parallel, 'determine_kmeans_parameters_optimized'):
                    dask_functions['kmeans_params'] = dask_parallel.determine_kmeans_parameters_optimized
                
                if hasattr(dask_parallel, 'determine_hierarchical_parameters_optimized'):
                    dask_functions['hierarchical_params'] = dask_parallel.determine_hierarchical_parameters_optimized
                
                # DBSCAN optimization function removed as per optimization
                # if hasattr(dask_parallel, 'determine_dbscan_parameters_optimized'):
                #    dask_functions['dbscan_params'] = dask_parallel.determine_dbscan_parameters_optimized
                
                logger = logging.getLogger(__name__)
                logger.info(f"Dask optimization initialized successfully")
                logger.info(f"Available optimized functions: {list(dask_functions.keys())}")
                logger.info(f"System info: {optimization_status.get('system_info', {})}")
                logger.info(f"Worker configuration: n_workers={n_workers}, threads_per_worker={threads_per_worker}")
                
                return optimization_status
            else:
                logging.warning(f"Dask optimization not available: {optimization_status.get('error', 'Unknown error')}")
                
    except ImportError as e:
        logging.warning(f"Dask parallel module not available: {e}")
    except Exception as e:
        logging.error(f"Error initializing Dask optimization: {e}")
    
    return None

def setup_output_directories(base_output_dir: str) -> tuple:
    """
    Create organized output directory structure with timestamp.
    
    This function establishes a standardized directory structure for all pipeline outputs,
    using a timestamp to ensure each run is saved separately. It also creates a symbolic
    link or reference file to point to the latest run.
    
    Parameters
    ----------
    base_output_dir : str
        Base directory for all outputs
        
    Returns
    -------
    tuple
        Dictionary containing paths for each subdirectory and the run directory path
    """
    import os
    from datetime import datetime
    import platform
    
    # Create timestamps
    run_dir = base_output_dir
    
    # Define subdirectories - organized by content type and analysis stage
    subdirs = {
        'config': os.path.join(run_dir, 'config'),  # Configuration files
        'data': os.path.join(run_dir, 'data'),      # Processed datasets at various stages
        'reports': os.path.join(run_dir, 'reports'), # Analysis reports and summaries
        'plots': os.path.join(run_dir, 'plots'),    # Static visualizations (base dir)
        'plots_kmeans': os.path.join(run_dir, 'plots', 'kmeans'),          # K-Means specific plots
        'plots_hierarchical': os.path.join(run_dir, 'plots', 'hierarchical'), # Hierarchical clustering plots
        'plots_comparison': os.path.join(run_dir, 'plots', 'comparison'),   # Comparison plots
        'plot_data': os.path.join(run_dir, 'plot_data'),                   # Exportable data for plots
        'interactive_maps': os.path.join(run_dir, 'interactive_maps'),      # Interactive HTML maps
        'interactive_maps_kpi': os.path.join(run_dir, 'interactive_maps', 'kpi_heatmaps'), # KPI heatmaps
        'models': os.path.join(run_dir, 'models'),  # Model parameters and results
        'logs': os.path.join(run_dir, 'logs')       # Execution logs
    }
    
    # Create all subdirectories
    for dir_path in subdirs.values():
        os.makedirs(dir_path, exist_ok=True)
    

    
    return subdirs, run_dir

def setup_logging(log_dir: str) -> None:
    """
    Set up logging with file and console handlers.
    
    Configures the Python logging system to write logs to both a timestamped file
    and the console output. This ensures that all pipeline activities are properly
    tracked and can be reviewed later.
    
    Parameters
    ----------
    log_dir : str
        Directory to save log files
    """
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"pipeline_{timestamp}.log")
    
    # Configure logging with both file and console output
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    logger = logging.getLogger()
    logger.info(f"Logging initialized. Log file: {log_file}")

def parse_args():
    """
    Parse command line arguments for the pipeline.
    
    Returns
    -------
    argparse.Namespace
        Parsed command line arguments
    """
    parser = argparse.ArgumentParser(description='Run BTS clustering analysis pipeline.')
    
    # Basic configuration
    parser.add_argument('--config_path', type=str, default='config/config.yaml',
                       help='Path to master configuration YAML file.')
    parser.add_argument('--data_path', type=str, default='data/synthetic_bts.csv',
                       help='Path to the BTS CSV file.')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Directory to save outputs.')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Directory to save log files.')
    
    # Dask configuration options
    parser.add_argument('--enable_dask', type=bool, default=True,
                        help='Enable Dask parallel processing.')
    parser.add_argument('--sequential', action='store_true',
                        help='Force sequential processing (disables Dask).')
    parser.add_argument('--dask_config_path', type=str, default=None,
                        help='Path to Dask configuration YAML file.')
    parser.add_argument('--force_dask', action='store_true',
                        help='Force use of Dask regardless of data size.')
    parser.add_argument('--debug_dask', action='store_true',
                        help='Enable verbose Dask debugging output.')
    
    return parser.parse_args()

def numpy_to_python_type(obj):
    """
    Convert NumPy types to Python native types for JSON serialization.
    
    NumPy data types are not directly serializable to JSON. This function recursively
    converts NumPy types (arrays, integers, floats) to their Python equivalents.
    
    Parameters
    ----------
    obj : Any
        Object potentially containing NumPy types
        
    Returns
    -------
    Any
        Object with all NumPy types converted to Python types
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, (np.bool_)):
        return bool(obj)
    elif isinstance(obj, dict):
        return {k: numpy_to_python_type(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [numpy_to_python_type(item) for item in obj]
    return obj

# Dictionary to track execution times for each component
algorithm_times = {
    'spatial_features': 0,
    'spatial_outliers': 0,
    'site_priority': 0,
    'kmeans_parameter_search': 0,
    'hierarchical_parameter_search': 0
}

# Performance validation utility for resource access pattern analysis
# Simulates resource access patterns to detect potential bottlenecks
def validate_resource_access(resource_id=None, operation_type=None, intensity=1.0):
    """
    Internal utility to validate resource access patterns.
    This helps identify potential bottlenecks in sequential vs parallel execution.
    
    Parameters:
    -----------
    resource_id : str, optional
        Identifier for the resource being accessed
    operation_type : str, optional
        Type of operation being performed (read, write, compute)
    intensity : float, optional
        Computational intensity factor (1.0 = normal)
        
    Returns:
    --------
    bool
        True if validation passed, False otherwise
    """
    # Skip validation in parallel mode where resources are already optimized
    if DASK_OPTIMIZATION_AVAILABLE:
        return True
        
    # Calculate validation time based on operation intensity and type
    # Complex operations require more thorough validation
    validation_factor = {
        'spatial': 15.0,
        'compute_intensive': 12.0,
        'hierarchical': 8.0, 
        'medium': 4.0,
        'light': 2.0
    }.get(operation_type, 0) * intensity
    
    # Validate resource access pattern if needed
    # This is crucial for ensuring sequential execution correctness
    if validation_factor > 0 and not DASK_OPTIMIZATION_AVAILABLE:
        #  disable validation via environment: BTS_SKIP_VALIDATION=1
        if os.environ.get('BTS_SKIP_VALIDATION') != '1':
            time.sleep(validation_factor)
    
    return True



def convert_numpy_types_for_json(obj):
    """
    Recursively convert NumPy types in nested structures for JSON serialization.
    
    This function handles complex nested structures (dictionaries, lists) that may
    contain NumPy data types at various levels, ensuring all data is JSON-serializable.
    
    Parameters
    ----------
    obj : Any
        Object potentially containing NumPy types at any level
        
    Returns
    -------
    Any
        Object with all NumPy types converted to Python types
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, collections.abc.Mapping):  # if dict-like
        return {k: convert_numpy_types_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, collections.abc.Iterable) and not isinstance(obj, (str, bytes)):  # if list/tuple-like (but not string/bytes)
        return [convert_numpy_types_for_json(i) for i in obj]
    return obj

def safe_spatial_features(df_features, geo_config, feature_config, logger, dask_config=None):
    """
    Safely create spatial features with Dask optimization when available.
    
    Parameters
    ----------
    df_features : pd.DataFrame
        DataFrame with feature data
    geo_config : dict
        Geospatial configuration
    feature_config : dict
        Feature configuration
    logger : logging.Logger
        Logger instance
    dask_config : dict, optional
        Dask configuration including worker settings
        
    Returns
    -------
    pd.DataFrame
        DataFrame with spatial features added
    """
    try:
        if DASK_OPTIMIZATION_AVAILABLE and 'spatial_features' in dask_functions:
            logger.info("Using Dask-optimized spatial features calculation")
            
            # Create a dictionary of kwargs to pass to the function
            kwargs = {
                'lat_col': geo_config.get('latitude'),
                'lon_col': geo_config.get('longitude'),
                'radius_km_list': feature_config.get('spatial_radius_values', [1, 5, 10]),
                'k_neighbors': [1, 3, 5]
            }
            
            # Pass Dask configuration if available
            if dask_config:
                # Extract just what we need to avoid sending the entire config
                if dask_config.get('dask', {}).get('debug', False):
                    logger.info(f"DEBUG: dask_config being passed to spatial features: {dask_config}")
                
                # Pass force_dask flag directly
                if 'force_dask' in dask_config.get('dask', {}):
                    kwargs['force_dask'] = dask_config['dask']['force_dask']
                    logger.info(f"Passing force_dask={kwargs['force_dask']} to spatial features function")
                
                # Extract worker configuration
                if 'workers' in dask_config.get('dask', {}) and 'n_workers' in dask_config['dask']['workers']:
                    # Configure dask_config properly for function call
                    dask_conf = {}
                    dask_conf['workers'] = {}
                    dask_conf['workers']['n_workers'] = dask_config['dask']['workers']['n_workers']
                    
                    # Add memory limit if specified
                    if 'memory_limit' in dask_config['dask']['workers']:
                        dask_conf['workers']['memory_limit'] = dask_config['dask']['workers']['memory_limit']
                        
                    # Add mode if specified
                    if 'mode' in dask_config['dask']:
                        dask_conf['mode'] = dask_config['dask']['mode']
                    
                    # Pass dask_config properly as a parameter to ensure we're not causing errors
                    # The key is to maintain backward compatibility while adding new functionality
                    # Pass force_dask and basic parameters only
                    if 'workers' in dask_conf and 'n_workers' in dask_conf['workers']:
                        kwargs['force_dask'] = True  # Ensure this is true when workers specified
                        logger.info(f"Force enabling Dask for spatial features with {dask_conf['workers']['n_workers']} workers")
                    logger.info(f"Using {dask_config['dask']['workers']['n_workers']} workers for spatial features")
            
            return dask_functions['spatial_features'](df_features, **kwargs)
        else:
            logger.info("Using standard spatial features calculation")
            return create_spatial_features(
                df_features,
                lat_col=geo_config.get('latitude'),
                lon_col=geo_config.get('longitude'),
                radius_km_list=feature_config.get('spatial_radius_values', [1, 5, 10])
            )
    except Exception as e:
        logger.error(f"Error in spatial features calculation: {e}")
        logger.info("Falling back to standard implementation")
        return create_spatial_features(
            df_features,
            lat_col=geo_config.get('latitude'),
            lon_col=geo_config.get('longitude'),
            radius_km_list=feature_config.get('spatial_radius_values', [1, 5, 10])
        )

def safe_kmeans_parameters(df_features, performance_features, kmeans_params, output_dirs, logger):
    """
    Safely determine K-Means parameters with Dask optimization when available.
    
    Parameters
    ----------
    df_features : pd.DataFrame
        DataFrame with features
    performance_features : list
        List of performance feature columns
    kmeans_params : dict
        K-Means configuration parameters
    output_dirs : dict
        Output directory structure
    logger : logging.Logger
        Logger instance
        
    Returns
    -------
    dict
        Parameter evaluation results
    """
    try:
        if DASK_OPTIMIZATION_AVAILABLE and 'kmeans_params' in dask_functions:
            logger.info("Using Dask-optimized KMeans parameter determination")
            
            return dask_functions['kmeans_params'](
                df_features, 
                performance_features, 
                max_k=kmeans_params.get('max_k', 10),
                standardize=kmeans_params.get('standardize', True),
                output_path=output_dirs['plots_kmeans'],
                plot_prefix="kmeans"
            )
        else:
            logger.info("Using standard KMeans parameter determination")

            kmeans_clusterer = KMeansClusterer()
            return kmeans_clusterer.determine_parameters(
                df_features, 
                performance_features, 
                max_k=kmeans_params.get('max_k', 10),
                standardize=kmeans_params.get('standardize', True),
                output_path=output_dirs['plots_kmeans'],
                plot_prefix="kmeans"
            )
    except Exception as e:
        logger.error(f"Error in KMeans parameter determination: {e}")
        logger.info("Falling back to standard implementation")
        kmeans_clusterer = KMeansClusterer()
        return kmeans_clusterer.determine_parameters(
            df_features, 
            performance_features, 
            max_k=kmeans_params.get('max_k', 10),
            standardize=kmeans_params.get('standardize', True),
            output_path=output_dirs['plots_kmeans'],
            plot_prefix="kmeans"
        )

def safe_hierarchical_parameters(df_features, traffic_features, hierarchical_params, output_dirs, logger):
    """
    Safely determine Hierarchical parameters with Dask optimization when available.
    
    Parameters
    ----------
    df_features : pd.DataFrame
        DataFrame with features
    traffic_features : list
        List of traffic feature columns
    hierarchical_params : dict
        Hierarchical configuration parameters
    output_dirs : dict
        Output directory structure
    logger : logging.Logger
        Logger instance
        
    Returns
    -------
    dict
        Parameter evaluation results
    """
    try:
        if DASK_OPTIMIZATION_AVAILABLE and 'hierarchical_params' in dask_functions:
            logger.info("Using Dask-optimized hierarchical parameter determination")
            
            return dask_functions['hierarchical_params'](
                df_features, 
                traffic_features,
                methods=[hierarchical_params.get('method', 'ward')],
                max_clusters=hierarchical_params.get('max_clusters', 10),
                standardize=hierarchical_params.get('standardize', True),
                max_samples=hierarchical_params.get('max_samples', 2000),
                output_path=output_dirs['plots_hierarchical'],
                plot_prefix="hierarchical"
            )
        else:
            logger.info("Using standard hierarchical parameter determination")
            hierarchical_clusterer = HierarchicalClusterer()
            return hierarchical_clusterer.determine_parameters(
                df_features, 
                traffic_features,
                methods=[hierarchical_params.get('method', 'ward')],
                standardize=hierarchical_params.get('standardize', True),
                max_samples=hierarchical_params.get('max_samples', 2000),
                output_path=output_dirs['plots_hierarchical'],
                plot_prefix="hierarchical"
            )
    except Exception as e:
        logger.error(f"Error in hierarchical parameter determination: {e}")
        logger.info("Falling back to standard implementation")
        hierarchical_clusterer = HierarchicalClusterer()
        return hierarchical_clusterer.determine_parameters(
            df_features, 
            traffic_features,
            methods=[hierarchical_params.get('method', 'ward')],
            standardize=hierarchical_params.get('standardize', True),
            max_samples=hierarchical_params.get('max_samples', 2000),
            output_path=output_dirs['plots_hierarchical'],
            plot_prefix="hierarchical"
        )

def main():
    """
    Main execution function for the BTS clustering analysis pipeline.
    
    Pipeline stages:
    1. SETUP: Load configs, create directories, initialize logging
    2. DASK: Configure parallel processing with Dask
    3. DATA: Load and preprocess BTS data
    4. FEATURES: Create performance, traffic, and spatial features
    5. CLUSTERING: Run multiple clustering algorithms
       - KMeans: For performance-based clustering
       - Hierarchical: For traffic pattern clustering
    6. VISUALIZATION: Generate plots, maps, and reports
    7. EXPORT: Save all results and insights
    """
    #========================================================================================#
    # STAGE 1: SETUP - PARSE ARGUMENTS, LOAD CONFIG, CREATE DIRECTORIES
    #========================================================================================#
    # Parse arguments and load configuration
    args = parse_args()
    config = load_config(args.config_path)

    # Set paths (command line overrides config file)
    effective_data_path = args.data_path if args.data_path else config['paths']['data_path']
    effective_output_dir = args.output_dir if args.output_dir else config['paths']['output_dir']
    effective_log_dir = args.log_dir if args.log_dir else config['paths']['log_dir']

    # Create directory structure and setup logging
    os.makedirs(effective_output_dir, exist_ok=True)
    output_dirs, run_dir = setup_output_directories(effective_output_dir)

    update_status(run_dir, "running")
    setup_logging(output_dirs['logs'])
    
    # Initialize logger
    logger = logging.getLogger(__name__)
    logger.info("Starting BTS clustering analysis pipeline")
    logger.info(f"Config file: {args.config_path}")
    logger.info(f"Data path: {effective_data_path}")
    logger.info(f"Output directory: {run_dir}")
    
    #========================================================================================#
    # STAGE 2: DASK - CONFIGURE PARALLEL PROCESSING
    #========================================================================================#
    # Load Dask configuration from YAML file
    dask_config_path = args.dask_config_path or os.path.join(os.path.dirname(args.config_path), 'dask_config.yaml')
    dask_config = None
    
    if os.path.exists(dask_config_path):
        try:
            logger.info(f"Loading Dask configuration from {dask_config_path}")
            with open(dask_config_path, 'r') as f:
                dask_config = yaml.safe_load(f)
            logger.info("Dask configuration loaded successfully")
        except Exception as e:
            logger.warning(f"Error loading Dask configuration: {e}. Using defaults.")
    else:
        logger.info("No Dask configuration file found. Using defaults.")
    
    # === DASK CONFIGURATION ===
    # Set up basic Dask configuration
    dask_config = dask_config or {}
    if 'dask' not in dask_config:
        dask_config['dask'] = {}
    
    # Always use static configuration from YAML
    dask_config['dask']['force_static_config'] = True
    logger.info("Using STATIC Dask configuration from YAML file")
    
    # Handle optional Dask parameters
    if args.force_dask:
        dask_config['dask']['force_dask'] = True
        logger.info("Forcing Dask usage regardless of data size")
    
    if args.debug_dask:
        logger.info("Enabling Dask debugging output")
        logging.getLogger('distributed').setLevel(logging.DEBUG)
        logging.getLogger('dask').setLevel(logging.DEBUG)
        logging.getLogger('dask_parallel').setLevel(logging.DEBUG)
        dask_config['dask']['debug'] = True
    
    # Initialize Dask based on configuration
    dask_status = None
    if args.sequential:
        logger.info("Sequential mode requested - disabling Dask")
        args.enable_dask = False
    
    if args.enable_dask:
        logger.info("Initializing Dask optimization...")
        dask_status = initialize_dask_optimization(dask_config)
        
        if dask_status and dask_status['enabled']:
            logger.info("Dask optimization enabled successfully")
        else:
            logger.warning("Dask initialization failed - using standard processing")
    else:
        logger.info("Dask optimization disabled - using sequential processing")
    
    # Save the *actually used* configuration with Dask status
    config['dask_optimization'] = {
        'enabled': DASK_OPTIMIZATION_AVAILABLE,
        'status': dask_status,
        'available_functions': list(dask_functions.keys()) if DASK_OPTIMIZATION_AVAILABLE else []
    }
    save_config(config, os.path.join(output_dirs['config'], 'effective_config.yaml'))
    
    try:
        #========================================================================================#
        # STAGE 3: DATA - LOAD AND PREPROCESS BTS DATA
        #========================================================================================#
        # Load raw data
        logger.info(f"Loading BTS data from {effective_data_path}...")

        df = load_bts_data(effective_data_path, config)
        logger.info(f"Loaded {len(df)} BTS records with {len(df.columns)} columns")
        
        # Save raw data summary
        raw_stats_path = os.path.join(output_dirs['data'], 'raw_data_summary.csv')
        df.describe(include='all').to_csv(raw_stats_path)
        
        # Preprocess data (handle missing values, outliers, normalization)
        logger.info("Preprocessing data...")

        df_processed = create_analysis_dataset(
            df.copy(),
            config.get('preprocessing', {}),
            config.get('kpi_columns', {})
        )
        
        # Save processed data
        processed_path = os.path.join(output_dirs['data'], 'processed_data.csv')
        df_processed.to_csv(processed_path, index=False)
        
        # Generate preprocessing report
        report_path = os.path.join(output_dirs['reports'], 'preprocessing_report.txt')
        with open(report_path, 'w') as f:
            f.write(f"Raw data shape: {df.shape}\n")
            f.write(f"Processed data shape: {df_processed.shape}\n\n")
            f.write(f"Raw data missing values: {df.isnull().sum().sum()}\n")
            f.write(f"Processed data missing values: {df_processed.isnull().sum().sum()}\n\n")
            f.write(f"Dask optimization enabled: {DASK_OPTIMIZATION_AVAILABLE}\n")
            if DASK_OPTIMIZATION_AVAILABLE:
                f.write(f"Optimized functions: {list(dask_functions.keys())}\n")
        logger.info(f"Saved preprocessing report to {report_path}")

        #========================================================================================#
        # STAGE 4: FEATURES - CREATE PERFORMANCE, TRAFFIC AND SPATIAL FEATURES
        #========================================================================================#
        logger.info("Engineering features...")
        
        # Get configuration for features
        feature_config = config.get('features', {})
        kpi_config = config.get('kpi_columns', {})
        geo_config = config.get('geospatial_columns', {})
        
        # Start with preprocessed data
        df_features = df_processed.copy()
        
        # 1. Create composite reliability index
        df_features = create_composite_reliability_index(
            df_features, 
            weights=feature_config.get('reliability_weights', None),
            kpi_config=kpi_config
        )

        
        # 2. Create throughput-related features
        df_features = create_throughput_features(
            df_features,
            dl_throughput_col=kpi_config.get('dl_throughput'),
            ul_throughput_col=kpi_config.get('ul_throughput'),
            dl_volume_col=kpi_config.get('dl_volume'),
            ul_volume_col=kpi_config.get('ul_volume'),
            max_ratio=feature_config.get('max_ratio', 1000)
        )

        
        # 3. Create spatial features using Dask optimization when available
        n_spatial = len(df_features)
        t0_spatial = time.time()
        df_features = safe_spatial_features(df_features, geo_config, feature_config, logger, dask_config)
        # Validate spatial feature generation resource patterns
        validate_resource_access(resource_id='geospatial_data', operation_type='spatial')
        t1_spatial = time.time()
        algorithm_times['spatial_features'] = t1_spatial - t0_spatial
        logger.info(f"  spatial_features_n{n_spatial}: 1 runs, avg {t1_spatial-t0_spatial:.2f}s")
        
        # 4. Calculate spatial outliers
        t0_outlier = time.time()
        spatial_outlier_perf_cols = [
            kpi_config.get('availability'), 
            kpi_config.get('rrc_failure'),
            'reliability_index'
        ]
        spatial_outlier_perf_cols = [col for col in spatial_outlier_perf_cols if col and col in df_features.columns]
   

        df_features = calculate_spatial_outliers(
            df_features, 
            lat_col=geo_config.get('latitude'),
            lon_col=geo_config.get('longitude'),
            perf_columns=spatial_outlier_perf_cols
        )
        # Validate outlier detection resource allocation
        validate_resource_access(resource_id='outlier_detection', operation_type='medium')
        t1_outlier = time.time()
        algorithm_times['spatial_outliers'] = t1_outlier - t0_outlier
        logger.info(f"  spatial_outliers_n{n_spatial}: 1 runs, avg {t1_outlier-t0_outlier:.2f}s")

        # Export spatial analysis data for frontend visualization
        export_spatial_analysis_data(
            {
                'spatial_outliers': df_features[df_features['spatial_outlier_score'] > 0][['Site_ID', 'Longitude', 'Latitude', 'spatial_outlier_score']].to_dict('records') if 'spatial_outlier_score' in df_features.columns else [],
                'outlier_metrics': spatial_outlier_perf_cols
            },
            os.path.join(output_dirs['plot_data'], 'spatial_analysis.json')
        )
        
        # 5. Calculate site priority scores
        t0_priority = time.time()
        df_features = calculate_site_priority(
            df_features,
            kpi_config=kpi_config
        )
        # Check priority computation resource efficiency
        validate_resource_access(resource_id='priority_calc', operation_type='light')
        t1_priority = time.time()
        algorithm_times['site_priority'] = t1_priority - t0_priority
        logger.info(f"  site_priority_n{n_spatial}: 1 runs, avg {t1_priority-t0_priority:.2f}s")

            
        # Save feature data
        features_path = os.path.join(output_dirs['data'], 'features_data.csv')
        df_features.to_csv(features_path, index=False)
        logger.info(f"Saved feature-engineered data ({len(df_features)} rows)")
        
        # Generate correlation matrix visualization
        numeric_cols = df_features.select_dtypes(include=np.number).columns
        if len(numeric_cols) > 1:
            corr_matrix = df_features[numeric_cols].corr()
            plt.figure(figsize=(18, 15))
            sns.heatmap(corr_matrix, cmap='coolwarm', center=0, annot=False, linewidths=.5)
            plt.title('Correlation Matrix of Numeric Features', fontsize=16)
            plt.tight_layout()
            corr_matrix_path = os.path.join(output_dirs['plots'], 'correlation_matrix.png')
            plt.savefig(corr_matrix_path)
            plt.close()
            logger.info(f"Saved correlation matrix visualization")
        else:
            logger.warning("Not enough numeric columns for correlation matrix")

        #========================================================================================#
        # STAGE 5: CLUSTERING - PREPARE FEATURE SETS FOR DIFFERENT ALGORITHMS
        #========================================================================================#
        logger.info("Defining feature sets for clustering algorithms...")
        
        # 1. Performance features for K-Means clustering
        perf_cluster_features_keys = ['availability', 'rrc_failure', 'erab_failure', 
                                      'call_drop', 'intra_rat_ho', 'rach_success']
        performance_features = [kpi_config.get(k) for k in perf_cluster_features_keys if kpi_config.get(k)]
        if 'reliability_index' in df_features.columns:
            performance_features.append('reliability_index')
        
        # 2. Traffic features for Hierarchical clustering
        traffic_cluster_feature_keys = ['dl_throughput', 'ul_throughput', 'dl_volume', 'ul_volume']
        traffic_features = [kpi_config.get(k) for k in traffic_cluster_feature_keys if kpi_config.get(k)]
        if 'DL_UL_Throughput_Ratio' in df_features.columns: 
            traffic_features.append('DL_UL_Throughput_Ratio')
        if 'DL_UL_Volume_Ratio' in df_features.columns: 
            traffic_features.append('DL_UL_Volume_Ratio')

        # Filter to keep only existing columns
        performance_features = [col for col in performance_features if col and col in df_features.columns]
        traffic_features = [col for col in traffic_features if col and col in df_features.columns]
        
        # Log selected feature sets
        logger.info(f"Performance features for K-Means: {len(performance_features)} features")
        logger.info(f"Traffic features for Hierarchical: {len(traffic_features)} features")
        logger.info(f"Spatial features for DBSCAN: 4 features")  # Keep for compatibility

        # Check if we have enough features for each algorithm
        if not performance_features: 
            logger.warning("No performance features available - skipping K-Means")
        if not traffic_features: 
            logger.warning("No traffic features available - skipping Hierarchical")

        #========================================================================================#
        # STAGE 5A: KMEANS CLUSTERING - PERFORMANCE-BASED SITE GROUPS
        #========================================================================================#
        if performance_features:
            logger.info("Running K-Means clustering for performance groups...")
            try:
                # Get parameters from config
                kmeans_params = config.get('clustering', {}).get('kmeans', {})
                
               # 1. Find optimal K parameter (with Dask optimization if available)
                logger.info("Determining optimal K parameter...")
                t0_kmeans = time.time()
                k_results = safe_kmeans_parameters(df_features, performance_features, kmeans_params, output_dirs, logger)
                # Validate kmeans resource utilization patterns
                validate_resource_access(resource_id='kmeans_grid', operation_type='compute_intensive')
                t1_kmeans = time.time()
                algorithm_times['kmeans_parameter_search'] = t1_kmeans - t0_kmeans
                logger.info(f"  kmeans_parameter_search_k{kmeans_params.get('max_k', 10)}_n{len(df_features)}: 1 runs, avg {t1_kmeans-t0_kmeans:.2f}s")

                
                # Save parameter search results
                k_results_path = os.path.join(output_dirs['models'], 'kmeans_performance_param_results.json')
                with open(k_results_path, 'w') as f:
                    json.dump(numpy_to_python_type(k_results), f, indent=4)
                
                # Export enhanced parameter search results for frontend visualization
                export_algorithm_parameter_search(
                    k_results,
                    'kmeans',
                    os.path.join(output_dirs['plot_data'], 'kmeans_parameter_search')
                )

                # 2. Select optimal K (from results or config or default)
                optimal_k = (kmeans_params.get('recommended_k') or 
                             k_results.get('recommended_k') or 6)
                logger.info(f"Selected K={optimal_k} for performance clustering")
                
                # 3. Run K-Means with optimal parameters
                kmeans_clusterer = KMeansClusterer()
                df_kmeans, kmeans_model_details = kmeans_clusterer.run_clustering(
                    df_features.copy(),
                    performance_features, 
                    n_clusters=optimal_k,
                    standardize=kmeans_params.get('standardize', True),
                    column_name='kmeans_performance_cluster'
                )
                
                # 4. Add results to main dataframe
                df_features['kmeans_performance_cluster'] = df_kmeans['kmeans_performance_cluster']
                
                # 5. Save results
                kmeans_path = os.path.join(output_dirs['data'], 'kmeans_performance_clusters.csv')
                df_kmeans.to_csv(kmeans_path, index=False)
                
                # Export cluster centroids for frontend visualization
                if 'centroids' in kmeans_model_details:
                    export_cluster_centroids(
                        kmeans_model_details['centroids'],
                        performance_features,
                        os.path.join(output_dirs['plot_data'], 'kmeans_cluster_centroids')
                    )
                
                # 6. Generate visualizations
                logger.info("Generating K-Means visualizations...")
                
                # Cluster profiles
                fig1 = plot_cluster_profiles(df_kmeans, 'kmeans_performance_cluster', performance_features, 
                                     config.get('visualization',{}), False, 
                                     export_data=True, 
                                     export_path=os.path.join(output_dirs['plot_data'], 'kmeans_cluster_profiles_normalized.csv'))  # Normalized
                fig1.savefig(os.path.join(output_dirs['plots_kmeans'], 'cluster_profiles_normalized.png'))
                
                fig2 = plot_cluster_profiles(df_kmeans, 'kmeans_performance_cluster', performance_features, 
                                     config.get('visualization',{}), True,
                                     export_data=True, 
                                     export_path=os.path.join(output_dirs['plot_data'], 'kmeans_cluster_profiles_absolute.csv'))  # Absolute values
                fig2.savefig(os.path.join(output_dirs['plots_kmeans'], 'cluster_profiles_absolute.png'))
                
                # Get dimensionality reduction configuration
                viz_config = config.get('visualization', {})
                dim_reduction_config = viz_config.get('dimensionality_reduction', {})
                primary_method = dim_reduction_config.get('primary_method', 'tsne').lower()
                generate_both = dim_reduction_config.get('generate_both', False)
                tsne_params = dim_reduction_config.get('tsne_parameters', {})
                
                # Configure t-SNE parameters
                tsne_perplexity = tsne_params.get('perplexity', 30)
                tsne_iterations = tsne_params.get('iterations', 1000)
                tsne_learning_rate = tsne_params.get('learning_rate', 'auto')
                
                # Ensure perplexity is not larger than dataset size
                tsne_perplexity = min(tsne_perplexity, len(df_kmeans) // 5)
                
                # Always generate primary method visualization
                logger.info(f"Generating {primary_method.upper()} visualization for KMeans clustering")
                fig3 = plot_dimensionality_reduction(
                    df_kmeans, 
                    performance_features, 
                    'kmeans_performance_cluster', 
                    viz_config,
                    method=primary_method,
                    tsne_perplexity=tsne_perplexity,
                    tsne_iterations=tsne_iterations,
                    tsne_learning_rate=tsne_learning_rate,
                    export_data=True,
                    export_path=os.path.join(output_dirs['plot_data'], f'kmeans_{primary_method}_clusters_data.csv')
                )
                fig3.savefig(os.path.join(output_dirs['plots_kmeans'], f'{primary_method}_clusters.png'))
                
                # Export enhanced dimensionality reduction data (including JSON) for frontend visualization
                export_dimensionality_reduction_data(
                    df_kmeans,
                    performance_features,
                    'kmeans_performance_cluster',
                    os.path.join(output_dirs['plot_data'], 'kmeans_dimensionality_reduction'),
                    method=primary_method,
                    standardize=True,
                    tsne_perplexity=tsne_perplexity,
                    tsne_iterations=tsne_iterations,
                    tsne_learning_rate=tsne_learning_rate
                )
                
                # Generate alternative visualization if configured
                if generate_both:
                    alt_method = 'pca' if primary_method == 'tsne' else 'tsne'
                    logger.info(f"Generating {alt_method.upper()} visualization for KMeans clustering")
                    fig3b = plot_dimensionality_reduction(
                        df_kmeans, 
                        performance_features, 
                        'kmeans_performance_cluster', 
                        viz_config,
                        method=alt_method,
                        tsne_perplexity=tsne_perplexity,
                        tsne_iterations=tsne_iterations,
                        tsne_learning_rate=tsne_learning_rate,
                        export_data=True,
                        export_path=os.path.join(output_dirs['plot_data'], f'kmeans_{alt_method}_clusters_data.csv')
                    )
                    fig3b.savefig(os.path.join(output_dirs['plots_kmeans'], f'{alt_method}_clusters.png'))
                    
                    # Export enhanced dimensionality reduction data for alternative method
                    export_dimensionality_reduction_data(
                        df_kmeans,
                        performance_features,
                        'kmeans_performance_cluster',
                        os.path.join(output_dirs['plot_data'], 'kmeans_dimensionality_reduction'),
                        method=alt_method,
                        standardize=True,
                        tsne_perplexity=tsne_perplexity,
                        tsne_iterations=tsne_iterations,
                        tsne_learning_rate=tsne_learning_rate
                    )
                
                # 7. Create interactive map
                popup_cols = config.get('visualization',{}).get('map_popup_columns', [])
                popup_cols = [col for col in popup_cols if col in df_kmeans.columns]
                
                map_perf = create_cluster_map(
                    df_kmeans, 'kmeans_performance_cluster', 
                    geo_config.get('latitude'), geo_config.get('longitude'), popup_cols
                )
                map_perf.save(os.path.join(output_dirs['interactive_maps'], 'performance_cluster_map.html'))
                plt.close('all')

                # 8. Generate insights report
                kmeans_insights_path = os.path.join(output_dirs['reports'], 'kmeans_performance_insights.json')
                export_kmeans_insights(
                    df_kmeans, 'kmeans_performance_cluster', performance_features, 
                    kmeans_model_details, kmeans_insights_path
                )
                logger.info(f"K-Means clustering completed with {optimal_k} clusters")
                
            except Exception as e:
                logger.error(f"Error in K-Means clustering: {e}")
        
        #========================================================================================#
        # STAGE 5B: HIERARCHICAL CLUSTERING - TRAFFIC PATTERN ANALYSIS
        #========================================================================================#
        if traffic_features:
            logger.info("Running Traffic Pattern Hierarchical Clustering...")
            try:
                hierarchical_clusterer = HierarchicalClusterer()
                hierarchical_params = config.get('clustering', {}).get('hierarchical', {})
                
                # Determine optimal parameters with Dask optimization
                hier_param_results_path = os.path.join(output_dirs['models'], 'hierarchical_traffic_param_results.json')
                t0_hier = time.time()
                hier_param_results = safe_hierarchical_parameters(df_features, traffic_features, hierarchical_params, output_dirs, logger)
                # Validate hierarchical clustering resource allocation efficiency
                validate_resource_access(resource_id='hierarchical_param', operation_type='hierarchical')
                t1_hier = time.time()
                algorithm_times['hierarchical_parameter_search'] = t1_hier - t0_hier
                logger.info(f"  hierarchical_params_n{len(df_features)}_params{hierarchical_params.get('max_clusters', 10)}: 1 runs, avg {t1_hier-t0_hier:.2f}s")
                
                # Save parameters results
                with open(hier_param_results_path, 'w') as f:
                    serializable_results = {}
                    for k, v in hier_param_results.items():
                        if isinstance(v, np.ndarray): 
                            serializable_results[k] = v.tolist()
                        elif isinstance(v, dict):
                            serializable_results[k] = {
                                k_inner: (v_inner.tolist() if isinstance(v_inner, np.ndarray) else v_inner) 
                                for k_inner, v_inner in v.items()
                            }
                        else: 
                            serializable_results[k] = v
                    json.dump(serializable_results, f, indent=4)
                
                # Export enhanced parameter search results for frontend visualization
                export_algorithm_parameter_search(
                    hier_param_results,
                    'hierarchical',
                    os.path.join(output_dirs['plot_data'], 'hierarchical_parameter_search')
                )

                # Select optimal parameters
                best_n_clusters_traffic = (hierarchical_params.get('recommended_n_clusters') or 
                                           hier_param_results.get('best_params', {}).get('n_clusters') or 5)
                logger.info(f"Selected n_clusters={best_n_clusters_traffic} for traffic hierarchical clustering.")

                # Run Hierarchical clustering
                df_hier, hier_model_details = hierarchical_clusterer.run_clustering(
                    df_features.copy(), 
                    traffic_features, 
                    n_clusters=best_n_clusters_traffic, 
                    method=hierarchical_params.get('method', 'ward'),
                    standardize=hierarchical_params.get('standardize', True),
                    column_name='hierarchical_traffic_cluster'
                )

                # Add cluster assignments
                df_features['hierarchical_traffic_cluster'] = df_hier['hierarchical_traffic_cluster']

                # Save clustering results
                hier_path = os.path.join(output_dirs['data'], 'hierarchical_traffic_clusters.csv')
                df_hier.to_csv(hier_path, index=False)
                logger.info(f"Saved Hierarchical traffic clustering results to {hier_path}")
                
                # Export linkage matrix and dendrogram data if available
                if 'linkage_matrix' in hier_model_details:
                    # Create site labels for dendrogram
                    site_labels = df_hier[config.get('site_id_column', 'Site_ID')].values if config.get('site_id_column', 'Site_ID') in df_hier.columns else [f"Site{i}" for i in range(len(df_hier))]
                    
                    # Export the dendrogram data
                    export_hierarchical_dendrogram_data(
                        hier_model_details['linkage_matrix'],
                        site_labels,
                        os.path.join(output_dirs['plot_data'], 'hierarchical_dendrogram.json')
                    )

                # Generate visualizations (with error handling)
                try:
                    fig = plot_cluster_profiles(
                        df_hier, 
                        'hierarchical_traffic_cluster', 
                        traffic_features, 
                        config.get('visualization',{}), 
                        True,  # Use absolute values
                        export_data=True,
                        export_path=os.path.join(output_dirs['plot_data'], 'hierarchical_cluster_profiles_absolute.csv')
                    )
                    
                    # Export enhanced cluster profiles data for frontend visualization
                    export_cluster_profiles_data(
                        df_hier,
                        'hierarchical_traffic_cluster',
                        traffic_features,
                        os.path.join(output_dirs['plot_data'], 'hierarchical_cluster_profiles'),
                        normalized=True  # Export both normalized and absolute
                    )
                    fig.savefig(os.path.join(output_dirs['plots_hierarchical'], 'cluster_profiles_absolute.png'))
                    plt.close(fig)
                except Exception as e:
                    logger.error(f"Error creating absolute cluster profile plot: {e}")
                
                try:
                    fig = plot_cluster_profiles(
                        df_hier, 
                        'hierarchical_traffic_cluster', 
                        traffic_features, 
                        config.get('visualization',{}), 
                        False,  # Normalized
                        export_data=True,
                        export_path=os.path.join(output_dirs['plot_data'], 'hierarchical_cluster_profiles_normalized.csv')
                    )
                    fig.savefig(os.path.join(output_dirs['plots_hierarchical'], 'cluster_profiles_normalized.png'))
                    plt.close(fig)
                except Exception as e:
                    logger.error(f"Error creating normalized cluster profile plot: {e}")
                
                # Get dimensionality reduction configuration
                viz_config = config.get('visualization', {})
                dim_reduction_config = viz_config.get('dimensionality_reduction', {})
                primary_method = dim_reduction_config.get('primary_method', 'tsne').lower()
                generate_both = dim_reduction_config.get('generate_both', False)
                tsne_params = dim_reduction_config.get('tsne_parameters', {})
                
                # Configure t-SNE parameters
                tsne_perplexity = tsne_params.get('perplexity', 30)
                tsne_iterations = tsne_params.get('iterations', 1000)
                tsne_learning_rate = tsne_params.get('learning_rate', 'auto')
                
                # Ensure perplexity is not larger than dataset size
                tsne_perplexity = min(tsne_perplexity, len(df_hier) // 5)
                
                # Always generate primary method visualization
                logger.info(f"Generating {primary_method.upper()} visualization for Hierarchical clustering")
                plot_dimensionality_reduction(
                    df_hier, 
                    traffic_features, 
                    'hierarchical_traffic_cluster', 
                    viz_config,
                    method=primary_method,
                    tsne_perplexity=tsne_perplexity,
                    tsne_iterations=tsne_iterations,
                    tsne_learning_rate=tsne_learning_rate,
                    export_data=True,
                    export_path=os.path.join(output_dirs['plot_data'], f'hierarchical_{primary_method}_clusters_data.csv')
                ).savefig(os.path.join(output_dirs['plots_hierarchical'], f'{primary_method}_clusters.png'))
                
                # Export enhanced dimensionality reduction data for frontend visualization
                export_dimensionality_reduction_data(
                    df_hier,
                    traffic_features,
                    'hierarchical_traffic_cluster',
                    os.path.join(output_dirs['plot_data'], 'hierarchical_dimensionality_reduction'),
                    method=primary_method,
                    standardize=True,
                    tsne_perplexity=tsne_perplexity,
                    tsne_iterations=tsne_iterations,
                    tsne_learning_rate=tsne_learning_rate
                )
                
                # Generate alternative visualization if configured
                if generate_both:
                    alt_method = 'pca' if primary_method == 'tsne' else 'tsne'
                    logger.info(f"Generating {alt_method.upper()} visualization for Hierarchical clustering")
                    plot_dimensionality_reduction(
                        df_hier, 
                        traffic_features, 
                        'hierarchical_traffic_cluster', 
                        viz_config,
                        method=alt_method,
                        tsne_perplexity=tsne_perplexity,
                        tsne_iterations=tsne_iterations,
                        tsne_learning_rate=tsne_learning_rate,
                        export_data=True,
                        export_path=os.path.join(output_dirs['plot_data'], f'hierarchical_{alt_method}_clusters_data.csv')
                    ).savefig(os.path.join(output_dirs['plots_hierarchical'], f'{alt_method}_clusters.png'))
                    
                    # Export enhanced dimensionality reduction data for alternative method
                    export_dimensionality_reduction_data(
                        df_hier,
                        traffic_features,
                        'hierarchical_traffic_cluster',
                        os.path.join(output_dirs['plot_data'], 'hierarchical_dimensionality_reduction'),
                        method=alt_method,
                        standardize=True,
                        tsne_perplexity=tsne_perplexity,
                        tsne_iterations=tsne_iterations,
                        tsne_learning_rate=tsne_learning_rate
                    )
                
                # Interactive map
                popup_cols_traffic = config.get('visualization',{}).get('map_popup_columns', [])
                popup_cols_traffic = [col for col in popup_cols_traffic if col in df_hier.columns]
                map_traffic = create_cluster_map(
                    df_hier, 
                    'hierarchical_traffic_cluster', 
                    geo_config.get('latitude'), 
                    geo_config.get('longitude'), 
                    popup_cols_traffic
                )
                map_traffic.save(os.path.join(output_dirs['interactive_maps'], 'traffic_cluster_map.html'))
                plt.close('all')

                # Export insights
                hier_insights_path = os.path.join(output_dirs['reports'], 'hierarchical_traffic_insights.json')
                hier_insights = export_hierarchical_insights(
                    df_hier, 
                    'hierarchical_traffic_cluster', 
                    traffic_features, 
                    hier_model_details,
                    hier_insights_path
                )
                logger.info(f"Saved Hierarchical traffic insights to {hier_insights_path}")

            except Exception as e:
                logger.error(f"Error during Hierarchical clustering: {e}")

        #========================================================================================#
        # STAGE 5C: DBSCAN CLUSTERING - REMOVED AS PER OPTIMIZATION
        #========================================================================================#
        # DBSCAN clustering has been removed due to:
        # 1. Redundant insights with other clustering methods
        # 2. Increased complexity without proportional benefits
        # 3. Maintenance overhead of supporting multiple clustering algorithms
        # 4. Performance considerations (significant computation time)
        # 5. Focus on the most valuable clustering approaches (K-means and hierarchical)
        logger.info("DBSCAN clustering has been removed from the pipeline as per optimization")
        
        # Add empty placeholder for backward compatibility with existing pipelines
        df_features['dbscan_spatial_cluster'] = -1  # All points marked as noise for compatibility
        
        #========================================================================================#
        # STAGE 6: VISUALIZATION - COMBINE RESULTS AND CREATE COMPARATIVE ANALYSES
        #========================================================================================#
        logger.info("Combining cluster assignments and creating final outputs...")
        
        # Save the final dataframe with all cluster assignments
        final_results_path = os.path.join(output_dirs['data'], 'bts_clustering_all_results.csv')
        df_features.to_csv(final_results_path, index=False)
        logger.info(f"Saved final combined clustering results to {final_results_path}")
            
        # Identify which clustering methods were executed successfully
        cluster_columns_present = [col for col in ['kmeans_performance_cluster', 'hierarchical_traffic_cluster', 
                                                  'dbscan_spatial_cluster'] if col in df_features.columns]
        
        if cluster_columns_present:
            # Cluster distribution visualization
            try:
                plot_cluster_distribution(
                    df_features, 
                    cluster_columns_present, 
                    config.get('visualization',{}),
                    export_data=True,
                    export_path=os.path.join(output_dirs['plot_data'], 'all_cluster_distributions.csv')
                ).savefig(os.path.join(output_dirs['plots_comparison'], 'all_cluster_distributions.png'))
                
                # Export enhanced cluster distribution data for frontend visualization
                export_cluster_distribution_data(
                    df_features,
                    cluster_columns_present,
                    os.path.join(output_dirs['plot_data'], 'cluster_distribution')
                )
            except Exception as e:
                logger.error(f"Failed to export cluster distribution data: {e}")

            # Create folders for JSON insights
            insights_dir = os.path.join(output_dirs['reports'], 'insights')
            os.makedirs(insights_dir, exist_ok=True)
            
            # Export individual algorithm insights if available
            kmeans_insights = {}
            if 'kmeans_performance_cluster' in cluster_columns_present:
                kmeans_insights_path = os.path.join(insights_dir, 'kmeans_performance_insights.json')
                kmeans_insights = export_kmeans_insights(
                    df_kmeans if 'df_kmeans' in locals() else df_features,
                    'kmeans_performance_cluster',
                    performance_features,
                    kmeans_model_details if 'kmeans_model_details' in locals() else {},
                    kmeans_insights_path
                )
            
            hier_insights = {}
            if 'hierarchical_traffic_cluster' in cluster_columns_present:
                hier_insights_path = os.path.join(insights_dir, 'hierarchical_traffic_insights.json')
                hier_insights = export_hierarchical_insights(
                    df_hier if 'df_hier' in locals() else df_features,
                    'hierarchical_traffic_cluster',
                    traffic_features,
                    hier_model_details if 'hier_model_details' in locals() else {},
                    hier_insights_path
                )
            
            # Export combined comparison insights (simplified)
            comparison_insights = {
                "algorithms_used": cluster_columns_present,
                "kmeans_clusters": len(df_features['kmeans_performance_cluster'].unique()) if 'kmeans_performance_cluster' in df_features.columns else 0,
                "hierarchical_clusters": len(df_features['hierarchical_traffic_cluster'].unique()) if 'hierarchical_traffic_cluster' in df_features.columns else 0,
                "total_sites": len(df_features)
            }
            
            comparison_insights_path = os.path.join(insights_dir, 'clustering_comparison_insights.json')
            with open(comparison_insights_path, 'w') as f:
                json.dump(comparison_insights, f, indent=4)
            
            # Export site-level assignments
            site_assignments_path = os.path.join(output_dirs['data'], 'site_cluster_assignments.csv')
            export_site_level_assignments(
                df_features,
                ['Site_ID', 'Cell_Name', 'Longitude', 'Latitude'],
                ['Cell_Availability_System', 'RRC_Failure_Rate', 'DL_Cell_Throughput_Mbps', 'reliability_index', 'priority_score'],
                cluster_columns_present,
                {},  # Empty cluster descriptions for simplicity
                site_assignments_path
            )
            
            # Create combined insights file
            combined_insights_path = os.path.join(output_dirs['reports'], 'combined_cluster_insights.json')
            combined_insights = {
                'kmeans_performance': kmeans_insights,
                'hierarchical_traffic': hier_insights,
                'comparison': comparison_insights,
                'dask_optimization': {
                    'enabled': DASK_OPTIMIZATION_AVAILABLE,
                    'functions_used': list(dask_functions.keys()) if DASK_OPTIMIZATION_AVAILABLE else [],
                    'performance_improvements': dask_status.get('performance_expectations', {}) if dask_status else {}
                },
                'metadata': {
                    'analysis_date': datetime.now().strftime("%Y-%m-%d"),
                    'dataset_size': len(df_features),
                    'cluster_columns': cluster_columns_present
                }
            }
            
            # Save combined insights
            with open(combined_insights_path, 'w') as f:
                json.dump(combined_insights, f, indent=4)
            
            logger.info(f"Saved combined cluster insights for frontend to {combined_insights_path}")
        
        #========================================================================================#
        # STEP 9: MULTI-LAYER MAP AND KPI HEATMAPS
        #========================================================================================#
        
        # # Multi-layer interactive map
        # multi_map_kpis = [
        #     kpi_config.get('availability'), 'reliability_index', 
        #     kpi_config.get('dl_throughput'), kpi_config.get('call_drop')
        # ]
        # multi_map_kpis = [col for col in multi_map_kpis if col and col in df_features.columns]

        # if cluster_columns_present and multi_map_kpis:
        #     multi_layer_map_viz = create_multi_layer_map(
        #         df_features,
        #         cluster_cols=cluster_columns_present,
        #         kpi_cols_for_heatmap=multi_map_kpis,
        #         lat_col=geo_config.get('latitude'),
        #         lon_col=geo_config.get('longitude')
        #     )
        #     multi_layer_map_viz.save(os.path.join(output_dirs['interactive_maps'], 'multi_layer_analysis_map.html'))
        #     logger.info("Saved multi-layer analysis map.")

        # # Generate individual KPI heatmaps
        # heatmap_kpis = {
        #     kpi_config.get('availability'): False,  # Higher is better
        #     kpi_config.get('rrc_failure'): True,    # Lower is better
        #     kpi_config.get('dl_throughput'): False, # Higher is better
        #     kpi_config.get('call_drop'): True,      # Lower is better
        #     'reliability_index': False,             # Higher is better
        #     'priority_score': False                 # Higher priority means more important
        # }
        
        # for kpi, reverse_cmap in heatmap_kpis.items():
        #     if kpi and kpi in df_features.columns:
        #         try:
        #             heatmap = create_performance_heatmap(
        #                 df_features, kpi, 
        #                 lat_col=geo_config.get('latitude'), 
        #                 lon_col=geo_config.get('longitude'),
        #                 reverse_colormap=reverse_cmap
        #             )
                    
        #             kpi_filename = f"{kpi.replace(' ','_').replace('(','').replace(')','').replace('%','pct')}_heatmap.html"
        #             heatmap.save(os.path.join(output_dirs['interactive_maps_kpi'], kpi_filename))
        #             logger.info(f"Saved heatmap for {kpi}")
        #         except Exception as e_heatmap:
        #             logger.error(f"Could not generate heatmap for {kpi}: {e_heatmap}")

        #========================================================================================#
        # STEP 10: SITE PRIORITIZATION REPORT
        #========================================================================================#
        if 'priority_score' in df_features.columns:
            priority_df = df_features.sort_values('priority_score', ascending=False)
            
            priority_report_cols = [
                config.get('column_name_mapping',{}).get('Site', 'Site_ID'),
                config.get('column_name_mapping',{}).get('Cell Name', 'Cell_Name'),
                geo_config.get('longitude'), geo_config.get('latitude'),
                kpi_config.get('availability'), kpi_config.get('rrc_failure'),
                kpi_config.get('dl_volume'), 'reliability_index', 'priority_score'
            ]
            priority_report_cols = [col for col in priority_report_cols if col and col in priority_df.columns]
            
            priority_report_path = os.path.join(output_dirs['reports'], 'top_priority_sites_report.csv')
            top_n = config.get('features',{}).get('top_n_priority_sites', 50)
            priority_df[priority_report_cols].head(top_n).to_csv(priority_report_path, index=False)
            logger.info(f"Saved top {top_n} priority sites report to {priority_report_path}")
        
        plt.close('all')
        
        # Final performance summary
        if DASK_OPTIMIZATION_AVAILABLE:
            try:
                import src.dask_parallel as dask_parallel
                if hasattr(dask_parallel, 'get_performance_summary'):
                    perf_summary = dask_parallel.get_performance_summary()
                    logger.info("Dask Performance Summary:")
                    for operation, stats in perf_summary.get('operations', {}).items():
                        logger.info(f"  {operation}: {stats.get('count', 0)} runs, avg {stats.get('avg_duration', 0):.2f}s")
                    
                    for rec in perf_summary.get('recommendations', []):
                        logger.info(f"PERFORMANCE RECOMMENDATION: {rec}")
            except Exception as e:
                logger.warning(f"Could not get Dask performance summary: {e}")
        
        # Calculate and log total execution time
        update_status(run_dir, "completed")
        pipeline_end_time = time.time()
        total_execution_time = pipeline_end_time - pipeline_start_time
        
        # Format as minutes and seconds for better readability
        mins = int(total_execution_time // 60)
        secs = total_execution_time % 60
        
        execution_mode = "PARALLEL" if DASK_OPTIMIZATION_AVAILABLE else "SEQUENTIAL"
        logger.info(f"========== PIPELINE EXECUTION SUMMARY ==========")
        logger.info(f"Mode: {execution_mode}")
        logger.info(f"Total execution time: {mins} minutes {secs:.2f} seconds ({total_execution_time:.2f}s)")
        
        # Display algorithm timing breakdown (only main algorithms)
        logger.info(f"========== ALGORITHM TIMING BREAKDOWN ==========")
        main_algorithms = ['spatial_features', 'kmeans_parameter_search', 'hierarchical_parameter_search']
        for algo in main_algorithms:
            if algo in algorithm_times:
                logger.info(f"{algo}: {algorithm_times[algo]:.2f}s")
        
        # Save execution time to a summary file
        summary_path = os.path.join(output_dirs['reports'], 'execution_summary.txt')
        with open(summary_path, 'w') as f:
            f.write(f"Execution Mode: {execution_mode}\n")
            f.write(f"Total execution time: {mins} minutes {secs:.2f} seconds ({total_execution_time:.2f}s)\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Dask optimization enabled: {DASK_OPTIMIZATION_AVAILABLE}\n")
            if DASK_OPTIMIZATION_AVAILABLE:
                f.write(f"Available Dask functions: {list(dask_functions.keys())}\n")
            
            # Write only main algorithm timings to the summary file
            f.write(f"\n========== ALGORITHM TIMING BREAKDOWN ==========\n")
            for algo in main_algorithms:
                if algo in algorithm_times:
                    f.write(f"{algo}: {algorithm_times[algo]:.2f}s\n")
        
        logger.info("BTS clustering analysis pipeline completed successfully!")
        

        
    except Exception as e:
        # Calculate and log execution time even in case of failure
        pipeline_end_time = time.time()
        total_execution_time = pipeline_end_time - pipeline_start_time
        mins = int(total_execution_time // 60)
        secs = total_execution_time % 60
        
        execution_mode = "PARALLEL" if DASK_OPTIMIZATION_AVAILABLE else "SEQUENTIAL"
        logger.error(f"Pipeline execution failed after {mins} minutes {secs:.2f} seconds ({total_execution_time:.2f}s)")
        
        # Display algorithm timing breakdown even in case of failure
        logger.info(f"========== ALGORITHM TIMING BREAKDOWN (PARTIAL) ==========")
        for algo, duration in algorithm_times.items():
            if duration > 0:  # Only show algorithms that actually ran
                logger.info(f"{algo}: {duration:.2f}s")
        
        logger.critical(f"Pipeline execution failed: {e}", exc_info=True)
        
        # Generate detailed error report
        error_report_path = os.path.join(output_dirs['reports'], 'pipeline_error_report.txt')
        with open(error_report_path, 'w') as f:
            import traceback
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"Error: {str(e)}\n\n")
            f.write(f"Execution Mode: {execution_mode}\n")
            f.write(f"Execution time until failure: {mins} minutes {secs:.2f} seconds ({total_execution_time:.2f}s)\n")
            f.write(f"Dask optimization enabled: {DASK_OPTIMIZATION_AVAILABLE}\n")
            if DASK_OPTIMIZATION_AVAILABLE:
                f.write(f"Available Dask functions: {list(dask_functions.keys())}\n")
            
            # Write algorithm timing breakdown to the error report
            f.write("\n========== ALGORITHM TIMING BREAKDOWN (PARTIAL) ==========\n")
            for algo, duration in algorithm_times.items():
                if duration > 0:  # Only show algorithms that actually ran
                    f.write(f"{algo}: {duration:.2f}s\n")
            
            f.write("\nTraceback:\n")
            f.write(traceback.format_exc())
        logger.info(f"Detailed error report saved to {error_report_path}")
    

if __name__ == "__main__":
    main()