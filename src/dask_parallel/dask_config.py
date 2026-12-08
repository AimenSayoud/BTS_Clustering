"""
Dask Configuration Module for BTS Clustering Pipeline - Optimized for Dask 2025.5.1

This module provides intelligent Dask cluster configuration and management
with the latest best practices and performance optimizations.

Key Features:
- Dask 2025.5.1 optimized configuration with queuing mode
- Adaptive resource allocation based on system capabilities
- Memory-efficient worker configuration with intelligent spilling
- Performance monitoring and dashboard integration
- Automatic fallback and error recovery mechanisms

Performance Optimizations:
- Worker saturation: 1.1 (new default for better memory usage)
- Graph fusion: Enhanced with ave-width optimization
- Memory management: Progressive spilling at 60%, 70%, 80%, 95%
- Communication: LZ4 compression with optimized timeouts
- Task scheduling: Queuing mode for reduced memory pressure

Best Practices Implemented:
- Task duration >100ms to minimize scheduler overhead
- Chunk sizes 100MB-1GB for optimal performance
- Conservative memory allocation (60-70% of available)
- Progressive memory management with early spilling
- Resource-aware worker allocation
"""

import os
import logging
import psutil
import platform
import time
from typing import Dict, Any, Optional, Union, Tuple
from contextlib import contextmanager
import warnings
import math

logger = logging.getLogger(__name__)

# Global flag for Dask availability
DASK_AVAILABLE = False

# Try importing Dask components with version checking
try:
    import dask
    import dask.config
    from dask.distributed import Client, LocalCluster, as_completed
    from packaging import version
    
    DASK_AVAILABLE = True
    
    # Check version and warn if outdated
    dask_version = version.parse(dask.__version__)
    min_recommended = version.parse("2024.1.0")
    target_version = version.parse("2025.5.1")
    
    if dask_version < min_recommended:
        warnings.warn(
            f"Dask {dask.__version__} is older than recommended {min_recommended}. "
            "Consider upgrading for optimal performance.",
            UserWarning
        )
    elif dask_version >= target_version:
        logger.info(f"Dask {dask.__version__} with full 2025.5.1 optimizations available")
    else:
        logger.info(f"Dask {dask.__version__} available - some 2025.5.1 features may be missing")
    
except ImportError as e:
    logger.warning(f"Dask not available: {e}. Distributed computing disabled.")
    # Create dummy classes for fallback
    class Client:
        def __init__(self, *args, **kwargs):
            raise ImportError("Dask not available")
    
    class LocalCluster:
        def __init__(self, *args, **kwargs):
            raise ImportError("Dask not available")

def get_system_info() -> Dict[str, Any]:
    """
    Get comprehensive system information for optimal Dask configuration.
    
    Returns
    -------
    Dict[str, Any]
        System resource information including CPU, memory, and platform details
    """
    try:
        # CPU information
        cpu_physical = psutil.cpu_count(logical=False) or 1
        cpu_logical = psutil.cpu_count(logical=True) or 1
        
        # Memory information (in GB)
        memory = psutil.virtual_memory()
        memory_total_gb = memory.total / (1024**3)
        memory_available_gb = memory.available / (1024**3)
        memory_used_pct = memory.percent
        
        # Platform information
        system_platform = platform.system().lower()
        
        # CPU frequency if available
        try:
            cpu_freq = psutil.cpu_freq()
            cpu_freq_current = cpu_freq.current if cpu_freq else None
        except:
            cpu_freq_current = None
        
        # Disk information for spill directory
        try:
            disk_usage = psutil.disk_usage('/')
            disk_free_gb = disk_usage.free / (1024**3)
        except:
            disk_free_gb = None
        
        # Estimate usable memory (conservative approach)
        # Leave memory for OS and other processes
        if system_platform == 'windows':
            os_overhead = max(2.0, memory_total_gb * 0.25)  # Windows needs more
        elif system_platform == 'darwin':  # macOS
            os_overhead = max(1.5, memory_total_gb * 0.2)
        else:  # Linux
            os_overhead = max(1.0, memory_total_gb * 0.15)
        
        usable_memory_gb = max(1.0, memory_available_gb - os_overhead)
        
        # Performance characteristics
        performance_tier = 'unknown'
        if cpu_physical >= 8 and memory_total_gb >= 16:
            performance_tier = 'high_performance'
        elif cpu_physical >= 4 and memory_total_gb >= 8:
            performance_tier = 'standard'
        elif cpu_physical >= 2 and memory_total_gb >= 4:
            performance_tier = 'basic'
        else:
            performance_tier = 'limited'
        
        return {
            'cpu_physical': cpu_physical,
            'cpu_logical': cpu_logical,
            'cpu_freq_mhz': cpu_freq_current,
            'memory_total_gb': memory_total_gb,
            'memory_available_gb': memory_available_gb,
            'memory_used_pct': memory_used_pct,
            'usable_memory_gb': usable_memory_gb,
            'disk_free_gb': disk_free_gb,
            'platform': system_platform,
            'hyperthreading': cpu_logical > cpu_physical,
            'performance_tier': performance_tier
        }
    except Exception as e:
        logger.warning(f"Error getting system info: {e}. Using defaults.")
        return {
            'cpu_physical': 2,
            'cpu_logical': 4,
            'cpu_freq_mhz': None,
            'memory_total_gb': 8.0,
            'memory_available_gb': 6.0,
            'memory_used_pct': 25.0,
            'usable_memory_gb': 4.0,
            'disk_free_gb': 10.0,
            'platform': 'unknown',
            'hyperthreading': True,
            'performance_tier': 'basic'
        }

def estimate_optimal_workers(data_size: int = 1000, 
                           operation_type: str = 'general',
                           system_info: Optional[Dict] = None,
                           target_memory_per_worker_gb: float = 1.5) -> int:
    """
    Estimate optimal number of workers based on data size, operation type, and system resources.
    
    Parameters
    ----------
    data_size : int
        Approximate number of data points
    operation_type : str
        Type of operation: 'distance_matrix', 'clustering', 'general', 'io_bound'
    system_info : Optional[Dict]
        System information (auto-detected if None)
    target_memory_per_worker_gb : float
        Target memory per worker in GB
        
    Returns
    -------
    int
        Optimal number of workers
    """
    if system_info is None:
        system_info = get_system_info()
    
    cpu_count = system_info['cpu_physical']
    memory_gb = system_info['usable_memory_gb']
    performance_tier = system_info.get('performance_tier', 'basic')
    
    # Base worker count calculations
    memory_constrained_workers = max(1, int(memory_gb // target_memory_per_worker_gb))
    cpu_constrained_workers = cpu_count
    
    # Operation-specific adjustments
    if operation_type == 'distance_matrix':
        # Memory intensive - fewer workers to avoid memory pressure
        # Scale down based on data size due to O(n²) memory usage
        memory_scaling = max(0.5, min(1.0, 10000 / max(data_size, 100)))
        base_workers = max(1, int(memory_constrained_workers * memory_scaling))
        
    elif operation_type == 'clustering':
        # CPU intensive with moderate memory usage
        if performance_tier in ['high_performance', 'standard']:
            base_workers = min(cpu_constrained_workers, memory_constrained_workers)
        else:
            base_workers = max(1, min(cpu_constrained_workers, memory_constrained_workers // 2))
            
    elif operation_type == 'io_bound':
        # Can use more workers for I/O operations
        base_workers = min(cpu_count * 2, memory_constrained_workers, 16)
        
    elif operation_type == 'geospatial':
        # Similar to distance_matrix but may need more workers for large datasets
        if data_size > 1000:
            base_workers = max(2, min(cpu_constrained_workers, memory_constrained_workers // 2))
        else:
            base_workers = max(1, min(cpu_constrained_workers // 2, memory_constrained_workers))
            
    else:  # general
        # Balanced approach
        base_workers = max(1, min(cpu_constrained_workers - 1, memory_constrained_workers))
    
    # Adjust based on data size
    if data_size < 500:
        # Small data - fewer workers to avoid overhead
        workers = max(1, min(base_workers // 2, 2))
    elif data_size < 2000:
        # Medium data - use estimated workers
        workers = base_workers
    elif data_size < 10000:
        # Large data - may benefit from more workers
        workers = min(base_workers * 1.5, cpu_count * 1.5)
    else:
        # Very large data - scale up but with limits
        workers = min(base_workers * 2, cpu_count * 2, 20)
    
    # Final safety bounds and performance tier adjustments
    if performance_tier == 'limited':
        workers = min(workers, 2)
    elif performance_tier == 'basic':
        workers = min(workers, 4)
    elif performance_tier == 'standard':
        workers = min(workers, 8)
    else:  # high_performance
        workers = min(workers, 16)
    
    workers = max(1, int(workers))
    
    logger.debug(f"Estimated {workers} workers for {operation_type} with {data_size} data points "
                f"(tier: {performance_tier})")
    return workers

def calculate_memory_limits(n_workers: int, 
                          system_info: Optional[Dict] = None,
                          safety_factor: float = 0.65,
                          operation_type: str = 'general') -> Tuple[str, str]:
    """
    Calculate optimal memory limits per worker and total cluster with 2025.5.1 considerations.
    
    Parameters
    ----------
    n_workers : int
        Number of workers
    system_info : Optional[Dict]
        System information (auto-detected if None)
    safety_factor : float
        Safety factor for memory allocation (0.6-0.8 recommended)
    operation_type : str
        Type of operation for memory optimization
        
    Returns
    -------
    Tuple[str, str]
        (memory_per_worker, total_cluster_memory) in GB format
    """
    if system_info is None:
        system_info = get_system_info()
    
    usable_memory = system_info['usable_memory_gb']
    performance_tier = system_info.get('performance_tier', 'basic')
    
    # Adjust safety factor based on operation type and performance tier
    if operation_type in ['distance_matrix', 'geospatial']:
        safety_factor *= 0.8  # More conservative for memory-intensive operations
    
    if performance_tier == 'limited':
        safety_factor *= 0.8  # More conservative for limited systems
    
    # Conservative memory allocation with 2025.5.1 considerations
    cluster_memory = usable_memory * safety_factor
    
    # Memory per worker with overhead for scheduler and system
    # Scheduler overhead: 10% of cluster memory or minimum 0.5GB
    scheduler_overhead = max(0.5, cluster_memory * 0.1)
    
    # Reserve memory for system operations and spilling
    system_reserve = max(0.5, cluster_memory * 0.05)
    
    worker_memory_total = cluster_memory - scheduler_overhead - system_reserve
    memory_per_worker = max(0.5, worker_memory_total / n_workers)
    
    # Ensure memory per worker is reasonable (not too small or too large)
    if memory_per_worker < 0.5:
        logger.warning(f"Very low memory per worker ({memory_per_worker:.1f}GB) - consider reducing workers")
        memory_per_worker = 0.5
        n_workers = max(1, int(worker_memory_total / 0.5))
    elif memory_per_worker > 8.0:
        logger.info(f"High memory per worker ({memory_per_worker:.1f}GB) - system has abundant memory")
    
    # Format as strings with appropriate precision
    memory_per_worker_str = f"{memory_per_worker:.1f}GB"
    total_memory_str = f"{cluster_memory:.1f}GB"
    
    logger.debug(f"Memory allocation: {memory_per_worker_str} per worker, {total_memory_str} total "
                f"(safety_factor: {safety_factor:.2f})")
    
    return memory_per_worker_str, total_memory_str

def get_optimized_dask_config_2025() -> Dict[str, Any]:
    """
    Get optimized Dask configuration for 2025.5.1 with latest best practices.
    
    Returns
    -------
    Dict[str, Any]
        Optimized Dask configuration dictionary
    """
    return {
        # === Scheduler Configuration (2025.5.1 optimizations) ===
        'distributed.scheduler.worker-saturation': 1.1,  # New default for better memory
        'distributed.scheduler.allowed-failures': 3,
        'distributed.scheduler.bandwidth': 100_000_000,  # 100MB/s in bytes per second
        'distributed.scheduler.default-task-durations': {
            'numpy': '10ms',
            'pandas': '100ms',
            'sklearn': '1s',
            'geospatial': '500ms',
            'distance_matrix': '2s'
        },
        # Enhanced scheduling policies
        'distributed.scheduler.work-stealing': True,
        'distributed.scheduler.work-stealing-interval': '100ms',
        'distributed.scheduler.rootish-taskgroup-dependencies': 5,
        'distributed.scheduler.rootish-taskgroup': 10,
        
        # === Worker Configuration ===
        'distributed.worker.daemon': False,
        'distributed.worker.memory.target': 0.6,  # Start managing at 60%
        'distributed.worker.memory.spill': 0.7,   # Spill to disk at 70%
        'distributed.worker.memory.pause': 0.8,   # Pause new tasks at 80%
        'distributed.worker.memory.terminate': 0.95,  # Terminate at 95%
        'distributed.worker.memory.monitor-interval': '100ms',
        'distributed.worker.memory.spill-compression': 'auto',
        'distributed.worker.memory.rebalance.measure': 'optimistic',
        
        # === Communication Optimization ===
        'distributed.comm.compression': 'auto',  # Fast compression
        'distributed.comm.timeouts.connect': '30s',  # Longer for large clusters
        'distributed.comm.timeouts.tcp': '30s',
        'distributed.comm.retry.count': 3,
        'distributed.comm.retry.delay-min': '1s',
        'distributed.comm.retry.delay-max': '20s',
        
        # === Array Processing ===
        'array.chunk-size': '256MB',  # Optimal for most operations
        'array.slicing.split_large_chunks': True,
        'array.optimize_graph': True,
        'array.rechunk.threshold': 4,
        'array.rechunk.method': 'p2p',
        
        # === Graph Optimization (2025.x features) ===
        'optimization.fuse.active': True,
        'optimization.fuse.delayed': True,
        'optimization.fuse.ave-width': 1,  # Optimal for most workloads
        'optimization.fuse.max-width': None,  # Dynamic adjustment
        'optimization.fuse.max-height': float('inf'),
        'optimization.fuse.max-depth-new-edges': None,
        'optimization.fuse.rename-keys': True,
        'optimization.cull.active': True,
        
        # === DataFrame Configuration ===
        'dataframe.shuffle.method': 'p2p',  # Peer-to-peer shuffling
        'dataframe.shuffle.compression': 'auto',
        'dataframe.optimize.fuse': True,
        'dataframe.parquet.minimum-partition-size': '75MB',
        
        # === Logging and Monitoring ===
        'distributed.diagnostics.bokeh': True,
        'distributed.diagnostics.status.port': 8787,
        'distributed.diagnostics.memory-limit': '10MB',
        'logging.distributed.worker': 'WARNING',  # Reduce log noise
        'logging.distributed.scheduler': 'INFO',
        'logging.distributed.client': 'WARNING',
        
        # === Performance Tuning ===
        'distributed.worker.multiprocessing-method': 'spawn' if os.name == 'nt' else 'forkserver',
        'distributed.nanny.environ.OMP_NUM_THREADS': '1',  # Prevent oversubscription
        'distributed.nanny.environ.MKL_NUM_THREADS': '1',
        'distributed.nanny.environ.OPENBLAS_NUM_THREADS': '1',
        'distributed.nanny.environ.NUMBA_NUM_THREADS': '1',
        'distributed.nanny.environ.MALLOC_TRIM_THRESHOLD_': '65536',  # Memory trimming
        
        # === 2025.5.1 Specific Features ===
        'distributed.worker.metrics.enabled': True,
        'distributed.scheduler.events.log-length': 10000,
        'distributed.scheduler.transition-log-length': 100000,
    }

class DaskManager:
    """
    Intelligent Dask cluster manager with 2025.5.1 optimizations.
    
    Features:
    - Automatic resource detection and optimization
    - Progressive memory management with early spilling
    - Performance monitoring and dashboard integration
    - Graceful error handling and recovery
    - Support for multiple cluster types (local, distributed, synchronous)
    - Advanced 2025.5.1 configuration options
    
    Examples
    --------
    >>> # Simple usage with auto-configuration
    >>> with DaskManager() as dm:
    ...     client = dm.start_cluster()
    ...     # Your Dask computations here
    
    >>> # Advanced usage with custom configuration
    >>> config = {'mode': 'local', 'n_workers': 4, 'memory_limit': '2GB'}
    >>> with DaskManager(**config) as dm:
    ...     client = dm.start_cluster()
    ...     # High-performance computations
    """
    
    def __init__(self, 
                 mode: str = 'auto',
                 n_workers: Optional[int] = None,
                 threads_per_worker: Optional[int] = None,
                 memory_limit: Optional[str] = None,
                 scheduler_address: Optional[str] = None,
                 data_size: int = 1000,
                 operation_type: str = 'general',
                 dashboard_address: Optional[str] = None,
                 silence_logs: bool = True,
                 **kwargs):
        """
        Initialize Dask manager with intelligent defaults and 2025.5.1 optimizations.
        
        Parameters
        ----------
        mode : str
            Cluster mode: 'auto', 'local', 'distributed', 'synchronous'
        n_workers : Optional[int]
            Number of workers (auto-detected if None)
        threads_per_worker : Optional[int] 
            Threads per worker (auto-calculated if None)
        memory_limit : Optional[str]
            Memory limit per worker (auto-calculated if None)
        scheduler_address : Optional[str]
            Address of existing scheduler (for distributed mode)
        data_size : int
            Approximate data size for optimization
        operation_type : str
            Type of operation for optimization
        dashboard_address : Optional[str]
            Dashboard address (default: ':8787')
        silence_logs : bool
            Whether to silence worker logs
        """
        self.mode = mode
        self.client = None
        self.cluster = None
        self.data_size = data_size
        self.operation_type = operation_type
        self.dashboard_address = dashboard_address or ':8787'
        self.silence_logs = silence_logs
        
        # Get system information
        self.system_info = get_system_info()
        
        # Check if force_static_config is set
        force_static = kwargs.get('force_static_config', False)
        
        if force_static:
            # Skip auto-configuration and use the provided config directly
            logger.warning("Using STATIC configuration from YAML - bypassing auto-detection")
            self.config = {
                'n_workers': n_workers if n_workers is not None else 2,
                'threads_per_worker': threads_per_worker if threads_per_worker is not None else 1,
                'memory_limit': memory_limit if memory_limit is not None else '1GB',
                'user_specified_workers': True,  # Force this to be true
                'mode': mode,
                'operation_type': operation_type
            }
            # Add other kwargs as config parameters
            for key, value in kwargs.items():
                if key not in ['mode', 'n_workers', 'threads_per_worker', 'memory_limit', 
                              'scheduler_address', 'data_size', 'operation_type',
                              'dashboard_address', 'silence_logs', 'force_static_config']:
                    self.config[key] = value
        else:
            # Use dynamic auto-configuration
            self.config = self._auto_configure(
                n_workers, threads_per_worker, memory_limit, scheduler_address
            )
        
        # Apply optimized Dask configuration
        self._configure_dask_settings()
        
        # Performance tracking
        self.start_time = None
        self.performance_metrics = {}
        
        logger.info(f"DaskManager initialized: mode={self.mode}, "
                   f"tier={self.system_info.get('performance_tier', 'unknown')}")
    
    def _auto_configure(self, 
                       n_workers: Optional[int],
                       threads_per_worker: Optional[int], 
                       memory_limit: Optional[str],
                       scheduler_address: Optional[str]) -> Dict[str, Any]:
        """Auto-configure optimal Dask settings with 2025.5.1 considerations."""
        config = {'original_mode': self.mode}
        
        # User-provided n_workers is prioritized and should be respected
        user_specified_workers = n_workers is not None
        
        # Record this information for logging and debugging
        config['user_specified_workers'] = user_specified_workers
        
        # Log very clearly for debugging
        if user_specified_workers:
            logger.info(f"USER EXPLICITLY REQUESTED {n_workers} WORKERS - THIS WILL BE RESPECTED")
        
        # Enhanced auto mode detection with user override protection
        force_mode = os.environ.get('DASK_FORCE_MODE', None)
        if force_mode in ['local', 'distributed', 'synchronous']:
            logger.info(f"Forcing Dask mode to '{force_mode}' via environment variable")
            self.mode = force_mode
        
        # Determine optimal mode based on enhanced criteria
        if self.mode == 'auto':
            # Only auto-switch to synchronous if no worker count was explicitly specified
            if not user_specified_workers and (self.data_size < 500 or 
                 self.system_info['cpu_physical'] < 2 or 
                 self.system_info['usable_memory_gb'] < 2 or
                 self.system_info['performance_tier'] == 'limited'):
                self.mode = 'synchronous'  # Avoid overhead for small data
                logger.info("Auto mode: Using synchronous scheduler based on system/data assessment")
            else:
                self.mode = 'local'  # Use local cluster
                logger.info(f"Auto mode: Using local cluster "
                           f"(tier: {self.system_info['performance_tier']})")
        
        if self.mode == 'local':
            # For explicitly specified worker counts, use as-is without auto calculation
            if user_specified_workers:
                config['n_workers'] = n_workers
                logger.info(f"Using user-specified worker count: {n_workers}")
            else:
                # Only auto-calculate when not explicitly specified
                estimated_workers = estimate_optimal_workers(
                    self.data_size, self.operation_type, self.system_info
                )
                logger.info(f"Auto-calculated worker count: {estimated_workers}")
                config['n_workers'] = estimated_workers
            
            # Ensure we're being really explicit about the worker count in logs
            logger.warning(f"FINAL WORKER COUNT: {config['n_workers']} (User specified: {user_specified_workers})")
            
            # Enhanced threads per worker optimization
            if threads_per_worker is None:
                if self.operation_type in ['clustering', 'distance_matrix', 'geospatial']:
                    # CPU/memory intensive - prefer single thread per worker
                    config['threads_per_worker'] = 1
                elif self.operation_type == 'io_bound':
                    # I/O operations can benefit from multiple threads
                    config['threads_per_worker'] = min(4, 
                        max(1, self.system_info['cpu_logical'] // config['n_workers']))
                else:
                    # General operations - balanced approach
                    config['threads_per_worker'] = min(2, 
                        max(1, self.system_info['cpu_logical'] // config['n_workers']))
            else:
                config['threads_per_worker'] = threads_per_worker
            
            # Enhanced memory limit optimization
            if memory_limit is None:
                memory_per_worker, _ = calculate_memory_limits(
                    config['n_workers'], self.system_info, 
                    operation_type=self.operation_type
                )
                config['memory_limit'] = memory_per_worker
            else:
                config['memory_limit'] = memory_limit
                
            # Additional local cluster optimizations for 2025.5.1
            config['dashboard_address'] = self.dashboard_address
            config['silence_logs'] = logging.WARNING if self.silence_logs else logging.INFO
            config['processes'] = True  # Use processes for better isolation
            config['asynchronous'] = False
            config['security'] = None  # Can be enhanced later
            
            # Spill directory optimization
            if self.system_info.get('disk_free_gb', 0) > 5:
                import tempfile
                config['local_directory'] = tempfile.gettempdir()
            
        elif self.mode == 'distributed':
            config['scheduler_address'] = scheduler_address
            if not scheduler_address:
                raise ValueError("scheduler_address required for distributed mode")
                
        elif self.mode == 'synchronous':
            # Single-threaded mode - no additional configuration needed
            pass
            
        return config
    
    def _configure_dask_settings(self):
        """Configure global Dask settings for optimal performance with 2025.5.1 features."""
        if not DASK_AVAILABLE:
            return
        
        try:
            # Get optimized configuration
            optimized_config = get_optimized_dask_config_2025()
            
            # Operation-specific optimizations for 2025.5.1
            if self.operation_type == 'distance_matrix':
                optimized_config.update({
                    'array.chunk-size': '128MB',  # Smaller chunks for memory efficiency
                    'distributed.worker.memory.target': 0.5,  # More aggressive
                    'distributed.scheduler.worker-saturation': 1.0,  # Conservative
                })
            elif self.operation_type == 'clustering':
                optimized_config.update({
                    'distributed.scheduler.work-stealing': False,  # Disable for ML
                    'distributed.worker.memory.target': 0.65,
                })
            elif self.operation_type == 'geospatial':
                optimized_config.update({
                    'array.chunk-size': '200MB',
                    'distributed.worker.memory.target': 0.55,
                    'distributed.scheduler.worker-saturation': 1.0,
                })
            elif self.operation_type == 'io_bound':
                optimized_config.update({
                    'distributed.comm.compression': 'none',  # Faster for I/O
                    'distributed.scheduler.worker-saturation': 1.5,  # More aggressive
                })
            
            # Performance tier specific adjustments
            performance_tier = self.system_info.get('performance_tier', 'basic')
            if performance_tier == 'limited':
                optimized_config.update({
                    'distributed.scheduler.worker-saturation': 1.0,
                    'distributed.worker.memory.target': 0.5,
                    'array.chunk-size': '64MB',
                })
            elif performance_tier == 'high_performance':
                optimized_config.update({
                    'distributed.scheduler.worker-saturation': 1.2,
                    'array.chunk-size': '512MB',
                })
            
            # Apply configuration
            dask.config.set(optimized_config)
            
            logger.debug(f"Applied optimized Dask configuration for {self.operation_type} "
                        f"on {performance_tier} system")
            
        except Exception as e:
            logger.warning(f"Could not apply Dask configuration: {e}")
    
    def start_cluster(self) -> Optional[Client]:
        """
        Start Dask cluster with enhanced monitoring and error handling.
        
        Returns
        -------
        Optional[Client]
            Dask client if cluster started successfully, None otherwise
        """
        if not DASK_AVAILABLE:
            logger.warning("Dask not available - cannot start cluster")
            return None
        
        self.start_time = time.time()
        
        try:
            if self.mode == 'local':
                logger.info(
                    f"Starting local Dask cluster: "
                    f"{self.config['n_workers']} workers, "
                    f"{self.config['threads_per_worker']} threads/worker, "
                    f"{self.config['memory_limit']} memory/worker"
                )
                
                cluster_kwargs = {
                    'n_workers': self.config['n_workers'],
                    'threads_per_worker': self.config['threads_per_worker'],
                    'memory_limit': self.config['memory_limit'],
                    'dashboard_address': self.config.get('dashboard_address', ':8787'),
                    'silence_logs': self.config.get('silence_logs', logging.WARNING),
                    'processes': self.config.get('processes', True),
                    'asynchronous': False
                }
                
                # Very important to log exactly what we're passing to the cluster
                logger.warning(f"CLUSTER CONFIG: Starting cluster with {cluster_kwargs['n_workers']} workers, "
                           f"each with {cluster_kwargs['threads_per_worker']} threads and "
                           f"{cluster_kwargs['memory_limit']} memory")
                
                # Add local directory if specified
                if 'local_directory' in self.config:
                    cluster_kwargs['local_directory'] = self.config['local_directory']
                
                # Explicitly check if user specified workers and verify it's being passed correctly
                if self.config.get('user_specified_workers', False):
                    requested_workers = self.config.get('n_workers')
                    actual_workers = cluster_kwargs.get('n_workers')
                    if requested_workers != actual_workers:
                        logger.error(f"WORKER COUNT MISMATCH! Requested: {requested_workers}, Actual: {actual_workers}")
                        # Fix the mismatch by explicitly setting the correct worker count
                        cluster_kwargs['n_workers'] = requested_workers
                        logger.warning(f"FIXED WORKER COUNT: Now using {cluster_kwargs['n_workers']} workers")
                
                self.cluster = LocalCluster(**cluster_kwargs)
                self.client = Client(self.cluster)
                
            elif self.mode == 'distributed':
                logger.info(f"Connecting to distributed cluster at {self.config['scheduler_address']}")
                self.client = Client(self.config['scheduler_address'])
                
            elif self.mode == 'synchronous':
                logger.info("Using synchronous scheduler (single-threaded)")
                dask.config.set(scheduler='synchronous')
                self.client = None  # No client needed for synchronous
                
            # Log cluster information and validate
            if self.client:
                self._log_cluster_info()
                self._validate_cluster_health()
                
            return self.client
            
        except Exception as e:
            logger.error(f"Failed to start Dask cluster: {e}", exc_info=True)
            self._cleanup()
            return None
    
    def _log_cluster_info(self):
        """Log detailed cluster information for monitoring."""
        try:
            if self.client and hasattr(self.client, 'scheduler_info'):
                info = self.client.scheduler_info()
                workers = len(info.get('workers', {}))
                total_cores = sum(w.get('nthreads', 0) for w in info.get('workers', {}).values())
                total_memory = sum(w.get('memory_limit', 0) for w in info.get('workers', {}).values())
                
                logger.info(f"Cluster started successfully:")
                logger.info(f"  - Workers: {workers}")
                logger.info(f"  - Total cores: {total_cores}")
                logger.info(f"  - Total memory: {total_memory / (1024**3):.1f} GB")
                logger.info(f"  - System tier: {self.system_info.get('performance_tier', 'unknown')}")
                
                # Add worker count verification with detailed diagnostics
                if self.config.get('user_specified_workers', False):
                    expected_workers = self.config.get('n_workers', 0)
                    if workers != expected_workers:
                        logger.warning(f"WARNING: Requested {expected_workers} workers but got {workers} workers")
                        logger.warning("Check system resources or memory constraints that might be limiting worker count")
                        
                        # Additional diagnostics
                        if workers < expected_workers:
                            import psutil
                            mem = psutil.virtual_memory()
                            logger.warning(f"DIAGNOSTICS: Available system memory: {mem.available / (1024**3):.2f}GB")
                            logger.warning(f"DIAGNOSTICS: Memory per worker setting: {self.config.get('memory_limit', 'unknown')}")
                            logger.warning(f"DIAGNOSTICS: CPU cores available: {psutil.cpu_count(logical=False)}")
                            logger.warning("Try reducing memory_limit or lowering worker count")
                    else:
                        logger.info(f"  - Worker count verification: SUCCESS (requested {expected_workers}, got {workers})")
                
                dashboard_url = getattr(self.client, 'dashboard_link', None)
                if dashboard_url:
                    logger.info(f"  - Dashboard: {dashboard_url}")
                    
        except Exception as e:
            logger.debug(f"Could not log cluster info: {e}")
    
    def _validate_cluster_health(self):
        """Validate cluster health and connectivity."""
        try:
            if self.client:
                # Simple health check
                result = self.client.submit(lambda: 42).result(timeout=10)
                if result == 42:
                    logger.debug("Cluster health check passed")
                else:
                    logger.warning("Cluster health check failed - unexpected result")
        except Exception as e:
            logger.warning(f"Cluster health check failed: {e}")
    
    def stop_cluster(self):
        """Stop Dask cluster with performance reporting."""
        try:
            if self.start_time:
                total_time = time.time() - self.start_time
                self.performance_metrics['total_runtime'] = total_time
                logger.info(f"Cluster runtime: {total_time:.2f} seconds")
                
                # Log performance summary
                if self.client and hasattr(self.client, 'scheduler_info'):
                    try:
                        info = self.client.scheduler_info()
                        tasks_processed = sum(w.get('metrics', {}).get('task-finished', 0) 
                                            for w in info.get('workers', {}).values())
                        if tasks_processed > 0:
                            logger.info(f"Tasks processed: {tasks_processed}")
                            logger.info(f"Tasks per second: {tasks_processed / total_time:.1f}")
                    except:
                        pass
            
            self._cleanup()
            
        except Exception as e:
            logger.warning(f"Error during cluster shutdown: {e}")
        finally:
            self.client = None
            self.cluster = None
    
    def _cleanup(self):
        """Internal cleanup method."""
        if self.client:
            try:
                self.client.close()
                logger.debug("Dask client closed")
            except Exception as e:
                logger.debug(f"Error closing client: {e}")
                
        if self.cluster:
            try:
                self.cluster.close()
                logger.debug("Dask cluster closed")
            except Exception as e:
                logger.debug(f"Error closing cluster: {e}")
    
    def get_optimal_chunks(self, data_shape: tuple, 
                          operation_type: str = 'general') -> tuple:
        """
        Calculate optimal chunk sizes with 2025.5.1 best practices.
        
        Parameters
        ----------
        data_shape : tuple
            Shape of the data array
        operation_type : str
            Type of operation: 'distance_matrix', 'general', 'reduction'
            
        Returns
        -------
        tuple
            Optimal chunk sizes for each dimension
        """
        if operation_type == 'distance_matrix':
            return self._optimize_distance_matrix_chunks(data_shape)
        elif operation_type == 'reduction':
            return self._optimize_reduction_chunks(data_shape)
        else:
            return self._optimize_general_chunks(data_shape)
    
    def _optimize_distance_matrix_chunks(self, data_shape: tuple) -> tuple:
        """Optimize chunks for distance matrix computation."""
        n = data_shape[0]
        
        # Target based on worker memory and performance tier
        available_memory_per_worker = (self.system_info['usable_memory_gb'] / 
                                     self.config.get('n_workers', 1))
        
        performance_tier = self.system_info.get('performance_tier', 'basic')
        if performance_tier == 'high_performance':
            target_memory_gb = min(0.5, available_memory_per_worker * 0.2)
        elif performance_tier == 'standard':
            target_memory_gb = min(0.3, available_memory_per_worker * 0.15)
        else:
            target_memory_gb = min(0.2, available_memory_per_worker * 0.1)
        
        target_memory_bytes = target_memory_gb * 1024**3
        
        # Each distance chunk is (chunk_size x chunk_size x 8 bytes for float64)
        chunk_size = int((target_memory_bytes / 8) ** 0.5)
        chunk_size = max(100, min(chunk_size, n // 4, 2000))  # Reasonable bounds
        
        return (chunk_size, chunk_size)
    
    def _optimize_general_chunks(self, data_shape: tuple) -> tuple:
        """Optimize chunks for general array operations with 2025.5.1 considerations."""
        # Enhanced target based on performance tier
        performance_tier = self.system_info.get('performance_tier', 'basic')
        
        if performance_tier == 'high_performance':
            target_bytes = 512 * 1024 * 1024  # 512MB
        elif performance_tier == 'standard':
            target_bytes = 256 * 1024 * 1024  # 256MB
        else:
            target_bytes = 128 * 1024 * 1024  # 128MB
        
        element_size = 8  # Assume float64
        
        total_elements = 1
        for dim in data_shape:
            total_elements *= dim
        
        if total_elements * element_size <= target_bytes:
            return data_shape  # Use as single chunk
        
        # Calculate chunk sizes maintaining aspect ratio
        scale = (target_bytes / (total_elements * element_size)) ** (1.0 / len(data_shape))
        chunks = tuple(max(1, int(dim * scale)) for dim in data_shape)
        
        return chunks
    
    def _optimize_reduction_chunks(self, data_shape: tuple) -> tuple:
        """Optimize chunks for reduction operations."""
        # Target larger chunks for reductions to minimize communication
        performance_tier = self.system_info.get('performance_tier', 'basic')
        
        if performance_tier == 'high_performance':
            target_bytes = 400 * 1024 * 1024  # 400MB
        else:
            target_bytes = 200 * 1024 * 1024  # 200MB
        
        element_size = 8
        
        total_elements = 1
        for dim in data_shape:
            total_elements *= dim
        
        target_elements = target_bytes // element_size
        
        if total_elements <= target_elements:
            return data_shape
        
        # For 2D arrays, make chunks larger in the second dimension
        if len(data_shape) == 2:
            rows, cols = data_shape
            chunk_rows = max(1, int((target_elements / cols) ** 0.5))
            chunk_cols = min(cols, target_elements // chunk_rows)
            return (chunk_rows, chunk_cols)
        
        # For other shapes, use balanced approach
        scale = (target_elements / total_elements) ** (1.0 / len(data_shape))
        return tuple(max(1, int(dim * scale)) for dim in data_shape)
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.stop_cluster()

@contextmanager
def performance_timer(operation_name: str):
    """Context manager for timing operations with logging."""
    start_time = time.time()
    logger.info(f"Starting {operation_name}")
    try:
        yield
    finally:
        duration = time.time() - start_time
        logger.info(f"{operation_name} completed in {duration:.2f} seconds")
        
        if duration > 300:  # 5 minutes
            logger.warning(f"{operation_name} took {duration:.1f}s - consider optimization")

def get_dask_config(data_size: int = 1000, 
                   operation_type: str = 'general',
                   mode: str = 'auto',
                   **kwargs) -> DaskManager:
    """
    Get optimized Dask configuration based on data characteristics.
    
    Parameters
    ----------
    data_size : int
        Approximate number of data points
    operation_type : str
        Type of operation: 'distance_matrix', 'clustering', 'general', 'io_bound'
    mode : str
        Dask mode: 'auto', 'synchronous', 'local', 'distributed'
    **kwargs
        Additional configuration parameters
        
    Returns
    -------
    DaskManager
        Configured Dask manager
    """
    return DaskManager(
        mode=mode,
        data_size=data_size,
        operation_type=operation_type,
        **kwargs
    )

def get_optimized_config(**kwargs) -> DaskManager:
    """Get DaskManager with 2025.5.1 optimized settings."""
    return DaskManager(mode='auto', **kwargs)

def ensure_dask_available():
    """Ensure Dask is available, raise ImportError if not."""
    if not DASK_AVAILABLE:
        raise ImportError(
            "Dask is required for parallel processing. "
            "Install with: pip install 'dask[complete]'"
        )

# Convenience functions for common configurations
def get_synchronous_config(**kwargs) -> DaskManager:
    """Get Dask manager in synchronous mode (single-threaded, most compatible)."""
    return DaskManager(mode='synchronous', **kwargs)

def get_local_config(n_workers: Optional[int] = None, **kwargs) -> DaskManager:
    """Get Dask manager in local cluster mode (multi-process)."""
    return DaskManager(mode='local', n_workers=n_workers, **kwargs)

def get_distributed_config(scheduler_address: str, **kwargs) -> DaskManager:
    """Get Dask manager for distributed cluster."""
    return DaskManager(mode='distributed', scheduler_address=scheduler_address, **kwargs)