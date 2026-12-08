import yaml
import os
from typing import Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)

def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file or use defaults.
    
    This function provides a flexible configuration system that:
    1. Defines sensible defaults for all settings
    2. Overrides them with values from a YAML file if provided
    3. Handles nested configuration structures with deep merging
    
    The default configuration includes comprehensive settings for:
    - File paths (data, output, logs)
    - Column name mappings for standardization
    - KPI columns categorized by type
    - Geospatial coordinate columns
    - Preprocessing strategies (missing values, outliers, normalization)
    - Feature engineering parameters
    - Clustering algorithm settings
    - Visualization preferences
    
    Parameters
    ----------
    config_path : Optional[str], optional
        Path to configuration YAML file, by default None.
        If None, a default configuration is returned.
        
    Returns
    -------
    Dict[str, Any]
        Configuration dictionary with all settings needed for the pipeline.
    """
    # Define the comprehensive default configuration structure
    # This serves as both the fallback when no config file is provided
    # and as the base that gets updated with file-provided values
    default_config = {
        'paths': {
            'data_path': 'data/synthetic_bts.csv',  # Path to input BTS data
            'output_dir': 'output',             # Directory for all outputs
            'log_dir': 'logs'                   # Directory for log files
        },
        'column_name_mapping': {
            # Maps original column names to standardized names
            # This ensures consistent naming regardless of input file format
            'Site': 'Site_ID',                                            # Site identifier
            'Cell Name': 'Cell_Name',                                     # Cell identifier
            'eNodeB Function Name': 'eNodeB_Name',                        # eNodeB identifier
            'LONGITUDE': 'Longitude',                                     # Longitude coordinate
            'LATITUDE': 'Latitude',                                       # Latitude coordinate
            'Cell Availability_Sys': 'Cell_Availability_System',          # System availability percentage
            'RRC Failure rate': 'RRC_Failure_Rate',                       # RRC setup failure rate
            'E-RAB Setup Failure rate': 'ERAB_Setup_Failure_Rate',        # E-RAB setup failure rate
            'Call Drop Rate (All)(%)': 'Call_Drop_Rate_All_Pct',          # Call drop rate percentage
            'Intra-RAT HO Succcess Rate(%)': 'Intra_RAT_HO_Success_Rate_Pct', # Handover success rate
            'PS IRAT HO Success Rate': 'PS_IRAT_HO_Success_Rate',         # Packet Switched Inter-RAT Handover
            'LTE_CSFB_Execution_Success_Rate(%)': 'LTE_CSFB_Execution_Success_Rate_Pct', # CSFB success rate
            'DL Cell Throughput(Mbps)': 'DL_Cell_Throughput_Mbps',        # Downlink cell throughput
            'UL Cell Throughput(Mbps)': 'UL_Cell_Throughput_Mbps',        # Uplink cell throughput
            'DL PDCP User Throughput_TTI (Mbps)': 'DL_PDCP_User_Throughput_TTI_Mbps', # DL user throughput
            'UL PDCP User Throughput (Mbps)': 'UL_PDCP_User_Throughput_Mbps', # UL user throughput
            'DL Data volume (GB)': 'DL_Data_Volume_GB',                   # DL data volume
            'UL Data Volume (GB)': 'UL_Data_Volume_GB',                   # UL data volume
            'RACH_Success_Rate(%)': 'RACH_Success_Rate_Pct'               # Random access success rate
        },
        'kpi_columns': {
            # Groups KPIs by category for easier reference in code
            # Each entry maps a logical name to the standardized column name
            
            # Reliability/Quality KPIs
            'availability': 'Cell_Availability_System',      # Overall availability
            'rrc_failure': 'RRC_Failure_Rate',               # Connection setup failures
            'erab_failure': 'ERAB_Setup_Failure_Rate',       # Bearer setup failures
            'call_drop': 'Call_Drop_Rate_All_Pct',           # Call drops
            'intra_rat_ho': 'Intra_RAT_HO_Success_Rate_Pct', # Handover success
            'csfb_success': 'LTE_CSFB_Execution_Success_Rate_Pct', # Circuit switched fallback
            'rach_success': 'RACH_Success_Rate_Pct',         # Random access success
            
            # Throughput/Capacity KPIs
            'dl_throughput': 'DL_Cell_Throughput_Mbps',      # Downlink speed
            'ul_throughput': 'UL_Cell_Throughput_Mbps',      # Uplink speed
            'dl_volume': 'DL_Data_Volume_GB',                # Downlink traffic volume
            'ul_volume': 'UL_Data_Volume_GB',                # Uplink traffic volume
        },
        'geospatial_columns': {
            # Identifies the columns containing coordinate data
            'latitude': 'Latitude',
            'longitude': 'Longitude'
        },
        'preprocessing': {
            # Settings for data cleaning and preparation
            'outlier_threshold': 2.5,  # IQR factor for outlier detection (standard value)
            'missing_value_strategy': 'median',  # Default imputation strategy (robust to outliers)
            'strategy_map': {
                # Column-specific missing value strategies
                'Cell_Availability_System': ['constant', {'value': 100.0}],  # Assume 100% when missing
                'DL_Data_Volume_GB': ['mean', {}],  # Mean preserves total volume
                'UL_Data_Volume_GB': ['mean', {}]   # Mean preserves total volume
            }
        },
        'features': {
            # Feature engineering parameters
            'reliability_weights': {
                # Weights for composite reliability index calculation
                # Higher weights for more critical metrics
                'Cell_Availability_System': 0.4,       # Primary indicator of site health
                'RRC_Success_Rate': 0.2,               # Critical for establishing connections
                'ERAB_Setup_Success_Rate': 0.2,        # Critical for service setup
                'Call_Success_Rate': 0.2               # Critical for voice service
            },
# Feature engineering parameters (continued)
            'spatial_radius_values': [1, 5, 10],  # Radii in km for spatial features
                                                  # (1km: immediate vicinity, 5km: local area, 10km: wider region)
            'max_ratio': 1000                     # Cap for ratio features to prevent infinity
                                                  # Protects against division by zero or very small values
        },
        'clustering': {
            'kmeans': {
                'max_k': 10,           # Maximum number of clusters to evaluate
                                       # Balances finding optimal k with computational efficiency
                'standardize': True,   # Standardize features before clustering
                                       # Ensures equal influence of features with different scales
                'recommended_k': None, # Can be set to override automatic selection
                'n_init': 10,          # Number of random initializations
                'max_iter': 300,       # Maximum iterations per run
                'tol': 1e-4           # Convergence tolerance
            },
            'hierarchical': {
                'method': 'ward',         # Linkage method (minimizes variance within clusters)
                                          # 'ward' works well for most BTS clustering tasks
                'max_samples': 1000,      # Maximum samples for linkage calculation
                                          # Balances accuracy with computational feasibility
                'standardize': True,      # Standardize features before clustering
                                          # Essential for distance-based clustering methods
                'recommended_n_clusters': None, # Can be set to override automatic selection
                'methods': ['ward', 'average', 'complete'] # Methods to evaluate
            },
            'dbscan': {
                'min_samples': 5,         # Minimum samples to form core point
                                          # Controls cluster size and noise sensitivity
                'standardize': True,      # Standardize features before clustering
                                          # Critical for density-based methods like DBSCAN
                'k': 5,                   # K-value for k-distance plot (epsilon selection)
                                          # Helps find appropriate density neighborhood
                'min_samples_range': [3, 5, 10, 15], # Range to test for min_samples
                'recommended_eps': None,  # Can be set to override automatic selection
                'recommended_min_samples': None # Can be set to override automatic selection
            }
        },
        'gpu': {
            # GPU-specific configuration
            'device_id': 0,           # GPU device to use
            'memory_fraction': 0.9,   # Fraction of GPU memory to allocate
            'use_gpu': True,          # Enable GPU acceleration
            'fallback_to_cpu': True,  # Fallback to CPU if GPU fails
            'algorithms': {
                'kmeans': {
                    'use_gpu': True,
                    'gpu_threshold': 100,  # Minimum samples to use GPU
                    'batch_size': 1000     # Batch size for large datasets
                },
                'dbscan': {
                    'use_gpu': True,
                    'gpu_threshold': 100,
                    'chunk_size': 1000     # Chunk size for distance calculations
                },
                'hierarchical': {
                    'use_gpu': True,
                    'gpu_threshold': 100,
                    'max_samples_direct': 10000 # Direct clustering threshold
                }
            }
        },
        'visualization': {
            'default_figsize': [12, 8],      # Default figure dimensions for plots (width, height)
                                             # Ensures readability and consistent styling
            'map_popup_columns': [           # Columns to show in map popups
                'Cell_Availability_System',   # Key availability metric
                'RRC_Failure_Rate',           # Key performance issue
                'DL_Cell_Throughput_Mbps'     # Key capacity metric
            ],
            'cmap': 'YlGnBu'                 # Default colormap for visualizations
                                             # 'YlGnBu' (yellow-green-blue) works well for most telecom metrics
        }
    }
    
    config = default_config.copy() # Start with defaults as the base configuration

    # No MPI config needed for GPU pipeline

    if config_path:
        try:
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    file_config = yaml.safe_load(f)
                
                if file_config: # Ensure file_config is not None (not an empty file)
                    # Update default with file values using deep recursive merging
                    # This preserves the complete configuration structure while
                    # allowing partial overrides from the file
                    def update_nested(d: Dict, u: Dict) -> Dict:
                        """
                        Recursively update a nested dictionary with values from another.
                        
                        This function performs a deep merge of dictionaries, allowing
                        partial updates at any level of the hierarchy. When a key exists
                        in both dictionaries but has a dictionary value, the function
                        recursively merges those nested dictionaries rather than
                        replacing the entire dictionary.
                        
                        For example, if the defaults contain:
                        {'clustering': {'kmeans': {'max_k': 10, 'standardize': True}}}
                        
                        And the file config contains:
                        {'clustering': {'kmeans': {'max_k': 15}}}
                        
                        The result will be:
                        {'clustering': {'kmeans': {'max_k': 15, 'standardize': True}}}
                        
                        This preserves all settings not explicitly overridden.
                        
                        Parameters
                        ----------
                        d : Dict
                            Base dictionary to update (typically defaults)
                        u : Dict
                            Dictionary with update values (typically from file)
                            
                        Returns
                        -------
                        Dict
                            Updated dictionary with merged values
                        """
                        for k, v in u.items():
                            if isinstance(v, dict): # if v is a dictionary
                                # Get the existing dict or an empty one if the key doesn't exist,
                                # then update it recursively with the values from v
                                d[k] = update_nested(d.get(k, {}), v) 
                            else:
                                # For non-dictionary values, simply replace
                                d[k] = v # update the value
                        return d
                    
                    config = update_nested(config, file_config)
                    logger.info(f"Loaded and merged configuration from {config_path}")
                else:
                    logger.warning(f"Config file {config_path} is empty. Using default configuration.")
            else:
                logger.warning(f"Config file {config_path} not found. Using default configuration.")
        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML from {config_path}: {e}. Using default configuration.")
        except Exception as e:
            logger.error(f"Error loading configuration from {config_path}: {e}. Using default configuration.")
    else:
        logger.info("No configuration file path provided. Using default configuration.")
    
    # GPU-specific configuration settings (if needed, can be added here)
        
    return config

def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save configuration to YAML file.
    
    This function preserves the complete configuration state, which is useful for:
    - Recording the exact settings used for a particular analysis run
    - Creating templates for future runs with similar parameters
    - Reproducing analyses with identical settings
    - Documenting the configuration for reference
    
    The function ensures the target directory exists and handles serialization
    of the configuration dictionary to YAML format.
    
    Parameters
    ----------
    config : Dict[str, Any]
        Configuration dictionary to save.
        This can be the default config, a custom config, or a merged config.
    config_path : str
        Path to save the configuration YAML file.
        Should include the filename with .yaml extension.
        
    Raises
    ------
    Exception
        If an error occurs while creating the directory or writing the file.
        The specific exception depends on the nature of the error (e.g.,
        PermissionError for access issues, OSError for I/O problems).
    """
    try:
        # Create directory if it doesn't exist
        # This ensures we can save even if the directory structure doesn't exist yet
        os.makedirs(os.path.dirname(config_path), exist_ok=True)
        
        with open(config_path, 'w') as f:
            # sort_keys=False preserves the logical ordering of configuration sections
            # default_flow_style=False creates a more readable, indented YAML format
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
            
        logger.info(f"Saved configuration to {config_path}")
    except Exception as e:
        logger.error(f"Error saving configuration to {config_path}: {e}")
        # Re-raise the exception to allow the caller to handle it
        raise