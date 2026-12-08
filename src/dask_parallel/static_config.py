"""
Static Dask Configuration Loader

This module provides functionality to load and apply static Dask configurations
from YAML files, eliminating runtime calculations and auto-detection.

This approach ensures consistent behavior across different environments
by using fixed values for worker counts, memory limits, and other settings.
"""

import os
import yaml
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

# Default config path
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                   "config", "dask_config.yaml")

def load_static_dask_config(config_path: str = None) -> Dict[str, Any]:
    """
    Load static Dask configuration from YAML file.
    
    Parameters
    ----------
    config_path : str, optional
        Path to the YAML configuration file. If None, uses the default location.
        
    Returns
    -------
    Dict[str, Any]
        The loaded configuration
    """
    path = config_path if config_path else DEFAULT_CONFIG_PATH
    
    try:
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded static Dask configuration from {path}")
        return config
    except Exception as e:
        logger.error(f"Failed to load Dask configuration from {path}: {e}")
        return {"dask": {"enabled": False}}

def get_static_dask_manager_config(operation_type: str = None) -> Dict[str, Any]:
    """
    Get DaskManager configuration with static values from YAML.
    
    Parameters
    ----------
    operation_type : str, optional
        Type of operation ('clustering', 'geospatial', 'data_processing')
        If provided, returns operation-specific configuration
        
    Returns
    -------
    Dict[str, Any]
        Configuration for DaskManager
    """
    config = load_static_dask_config()
    dask_config = config.get('dask', {})
    
    # Base configuration from workers section
    manager_config = {
        'mode': dask_config.get('mode', 'local'),
        'n_workers': dask_config.get('workers', {}).get('n_workers', 2),
        'threads_per_worker': dask_config.get('workers', {}).get('threads_per_worker', 1),
        'memory_limit': dask_config.get('workers', {}).get('memory_limit', '1GB'),
        'dashboard_address': dask_config.get('monitoring', {}).get('dashboard_address', ':8787'),
    }
    
    # Override with operation-specific settings if available and requested
    if operation_type and operation_type in dask_config.get('operations', {}):
        op_config = dask_config['operations'][operation_type]
        for key in ['n_workers', 'threads_per_worker', 'memory_limit']:
            if key in op_config:
                manager_config[key] = op_config[key]
        
        # Set operation type for logging purposes
        manager_config['operation_type'] = operation_type
    
    # Add force flag to ensure the config is used
    manager_config['force_static_config'] = True
    
    logger.warning(f"Using STATIC Dask configuration: {manager_config}")
    return manager_config

def create_static_dask_client(operation_type: str = None):
    """
    Create a Dask client using static configuration.
    
    Parameters
    ----------
    operation_type : str, optional
        Type of operation for specialized configuration
        
    Returns
    -------
    Client
        Dask client or None if creation fails
    """
    try:
        from dask.distributed import Client, LocalCluster
        
        # Get static configuration
        config = get_static_dask_manager_config(operation_type)
        
        # Create cluster with static parameters
        cluster = LocalCluster(
            n_workers=config['n_workers'],
            threads_per_worker=config['threads_per_worker'],
            memory_limit=config['memory_limit'],
            dashboard_address=config.get('dashboard_address', ':8787'),
            processes=True
        )
        
        client = Client(cluster)
        logger.info(f"Created Dask client with {config['n_workers']} workers")
        return client
    except ImportError:
        logger.warning("Dask not available - cannot create client")
        return None
    except Exception as e:
        logger.error(f"Failed to create Dask client: {e}")
        return None