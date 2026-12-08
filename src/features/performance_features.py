import pandas as pd
import numpy as np
from typing import Dict, Optional
import logging

logger = logging.getLogger(__name__)

def create_composite_reliability_index(df: pd.DataFrame, weights: Optional[Dict[str, float]] = None, 
                                       kpi_config: Optional[Dict] = None) -> pd.DataFrame:
    """
    Create a composite reliability index from availability and failure metrics.
    
    This function combines multiple reliability-related KPIs into a single index that
    provides an overall measure of site reliability. Each component KPI is weighted
    according to its relative importance. The function handles the conversion of
    failure rates to success rates to ensure all components are aligned (higher = better).
    
    Parameters
    ----------
    df : pd.DataFrame
        Processed BTS data with reliability metrics.
    weights : Optional[Dict[str, float]], optional
        Dictionary mapping column names to weights, by default None.
        The weights determine each KPI's contribution to the composite index.
        The weights will be normalized to sum to 1.0.
    kpi_config : Optional[Dict], optional
        KPI column configuration mapping generic names to actual column names, by default None.
        
    Notes
    -----
    Default weights (if not provided):
    - Cell Availability_Sys: 0.4 (Primary indicator of site reliability)
    - RRC_Success_rate: 0.2 (Critical for call establishment)
    - E-RAB_Setup_Success_rate: 0.2 (Critical for data session establishment)
    - Call_Success_Rate: 0.2 (Critical for voice service quality)
    
    Returns
    -------
    pd.DataFrame
        BTS data with added reliability index column
    """
    df_features = df.copy()
    
    # Map KPI column names if kpi_config is provided
    # This allows the function to work with different column naming conventions
    availability_col = 'Cell Availability_Sys'  # Default column name
    rrc_failure_col = 'RRC Failure rate'
    erab_failure_col = 'E-RAB Setup Failure rate'
    call_drop_col = 'Call Drop Rate (All)(%)'
    
    if kpi_config:
        # Map column names using kpi_config if provided
        if kpi_config.get('availability'):
            availability_col = kpi_config.get('availability')
        if kpi_config.get('rrc_failure'):
            rrc_failure_col = kpi_config.get('rrc_failure')
        if kpi_config.get('erab_failure'):
            erab_failure_col = kpi_config.get('erab_failure')
        if kpi_config.get('call_drop'):
            call_drop_col = kpi_config.get('call_drop')
    
    # Convert failure metrics to success metrics
    # This ensures all components are aligned (higher = better)
    if rrc_failure_col in df.columns:
        df_features['RRC_Success_rate'] = 100 - df_features[rrc_failure_col]
    
    if erab_failure_col in df.columns:
        df_features['E-RAB_Setup_Success_rate'] = 100 - df_features[erab_failure_col]
    
    if call_drop_col in df.columns:
        df_features['Call_Success_Rate'] = 100 - df_features[call_drop_col]
    
    # Default weights if not provided
    # These weights were chosen based on industry standards and the relative
    # importance of each metric to overall service quality
    if weights is None:
        weights = {
            availability_col: 0.4,              # Availability is most important
            'RRC_Success_rate': 0.2,            # Connection success
            'E-RAB_Setup_Success_rate': 0.2,    # Bearer setup success
            'Call_Success_Rate': 0.2            # Voice call success
        }
    
    # Create list of available components
    # Only use columns that are actually in the dataframe
    component_columns = [col for col in weights.keys() if col in df_features.columns]
    
    if component_columns:
        # Recalculate weights based on available components
        # This ensures the weights still sum to 1.0 even if some components are missing
        total_weight = sum(weights[col] for col in component_columns)
        
        if total_weight > 0:
            # Calculate weighted sum for reliability index
            df_features['reliability_index'] = sum(
                df_features[col] * (weights[col] / total_weight)
                for col in component_columns
            )
            
            logger.info(f"Created reliability index using {component_columns} with normalized weights")
            
            # Log the importance of each component
            for col in component_columns:
                normalized_weight = weights[col] / total_weight
                logger.info(f"  - {col}: {normalized_weight:.2f} weight")
        else:
            logger.warning("Cannot create reliability index: total weight is zero")
    else:
        logger.warning("Cannot create reliability index: no required components available")
    
    return df_features

def ratio_with_limit(numerator: pd.Series, denominator: pd.Series, 
                    epsilon: float = 1e-6, max_ratio: float = 1000) -> pd.Series:
    """
    Calculate ratio with protection against division by zero and extreme values.
    
    When calculating ratios between metrics (e.g., DL/UL throughput ratio), special
    handling is needed for edge cases like:
    1. Division by zero (when denominator is zero)
    2. Very small denominators leading to extremely large ratios
    
    This function adds a small epsilon to the denominator to prevent division by zero
    and caps the result at a maximum value to prevent outliers from skewing analyses.
    
    Parameters
    ----------
    numerator : pd.Series
        Numerator values in the ratio calculation
    denominator : pd.Series
        Denominator values in the ratio calculation
    epsilon : float, optional
        Small value added to denominator to avoid division by zero, by default 1e-6.
        This value should be small enough to not significantly impact valid ratios.
    max_ratio : float, optional
        Maximum allowed ratio value, by default 1000.
        Ratios exceeding this value are capped, preventing extreme outliers.
        
    Returns
    -------
    pd.Series
        Capped ratio values with division by zero protection
    """
    # Add epsilon to denominator to prevent division by zero
    # This ensures the operation is safe even when denominator contains zeros
    raw_ratio = numerator / (denominator + epsilon)
    
    # Cap the ratio at max_ratio to prevent extreme values
    # This helps maintain reasonable scales in downstream analyses
    return np.minimum(raw_ratio, max_ratio)

def create_throughput_features(df: pd.DataFrame, 
                             dl_throughput_col: str = None, 
                             ul_throughput_col: str = None,
                             dl_volume_col: str = None, 
                             ul_volume_col: str = None,
                             max_ratio: float = 1000) -> pd.DataFrame:
    """
    Create throughput-related features and derived metrics.
    
    This function generates several derived metrics from raw throughput and data volume
    measurements, including:
    1. DL/UL throughput ratio (indicates traffic asymmetry)
    2. DL/UL volume ratio (indicates data consumption patterns)
    3. Throughput per GB (efficiency metric)
    4. Total throughput and volume (aggregate capacity metrics)
    
    These derived features provide additional context for understanding traffic patterns
    and network utilization.
    
    Parameters
    ----------
    df : pd.DataFrame
        Processed BTS data with throughput and volume metrics
    dl_throughput_col : str, optional
        Column name for DL throughput, by default None (uses 'DL Cell Throughput(Mbps)')
    ul_throughput_col : str, optional
        Column name for UL throughput, by default None (uses 'UL Cell Throughput(Mbps)')
    dl_volume_col : str, optional
        Column name for DL volume, by default None (uses 'DL Data volume (GB)')
    ul_volume_col : str, optional
        Column name for UL volume, by default None (uses 'UL Data Volume (GB)')
    max_ratio : float, optional
        Maximum allowed ratio for derived features, by default 1000.
        Prevents extreme outliers from skewing analyses.
        
    Returns
    -------
    pd.DataFrame
        BTS data with added throughput-related features
    """
    df_features = df.copy()
    
    # Set default column names if not provided
    # This allows the function to work with different column naming conventions
    dl_tp_col = dl_throughput_col if dl_throughput_col and dl_throughput_col in df.columns else 'DL Cell Throughput(Mbps)'
    ul_tp_col = ul_throughput_col if ul_throughput_col and ul_throughput_col in df.columns else 'UL Cell Throughput(Mbps)'
    dl_vol_col = dl_volume_col if dl_volume_col and dl_volume_col in df.columns else 'DL Data volume (GB)'
    ul_vol_col = ul_volume_col if ul_volume_col and ul_volume_col in df.columns else 'UL Data Volume (GB)'
    
    #----------------------------------------------------------------------------------------#
    # Create DL/UL throughput ratio
    #----------------------------------------------------------------------------------------#
    # This indicates traffic asymmetry (higher values mean more downlink-heavy traffic)
    if dl_tp_col in df.columns and ul_tp_col in df.columns:
        df_features['DL_UL_Throughput_Ratio'] = ratio_with_limit(
            df_features[dl_tp_col],
            df_features[ul_tp_col],
            max_ratio=max_ratio
        )
        logger.info(f"Created DL/UL Throughput Ratio feature (capped at {max_ratio})")
    
    #----------------------------------------------------------------------------------------#
    # Create DL/UL volume ratio
    #----------------------------------------------------------------------------------------#
    # This indicates data consumption patterns (higher values mean more download-heavy usage)
    if dl_vol_col in df.columns and ul_vol_col in df.columns:
        df_features['DL_UL_Volume_Ratio'] = ratio_with_limit(
            df_features[dl_vol_col],
            df_features[ul_vol_col],
            max_ratio=max_ratio
        )
        logger.info(f"Created DL/UL Volume Ratio feature (capped at {max_ratio})")
    
    #----------------------------------------------------------------------------------------#
    # Create throughput per GB (efficiency metric)
    #----------------------------------------------------------------------------------------#
    # This indicates how efficiently the network delivers data
    # Higher values suggest better throughput for the amount of data transferred
    if dl_tp_col in df.columns and dl_vol_col in df.columns:
        df_features['DL_Throughput_per_GB'] = ratio_with_limit(
            df_features[dl_tp_col],
            df_features[dl_vol_col],
            max_ratio=max_ratio
        )
        logger.info(f"Created DL Throughput per GB feature (capped at {max_ratio})")
    
    if ul_tp_col in df.columns and ul_vol_col in df.columns:
        df_features['UL_Throughput_per_GB'] = ratio_with_limit(
            df_features[ul_tp_col],
            df_features[ul_vol_col],
            max_ratio=max_ratio
        )
        logger.info(f"Created UL Throughput per GB feature (capped at {max_ratio})")
    
    #----------------------------------------------------------------------------------------#
    # Create total throughput and volume features
    #----------------------------------------------------------------------------------------#
    # These provide aggregate measures of site capacity
    if dl_tp_col in df.columns and ul_tp_col in df.columns:
        df_features['Total_Throughput'] = df_features[dl_tp_col] + df_features[ul_tp_col]
        logger.info("Created Total Throughput feature")
    
    if dl_vol_col in df.columns and ul_vol_col in df.columns:
        df_features['Total_Data_Volume'] = df_features[dl_vol_col] + df_features[ul_vol_col]
        logger.info("Created Total Data Volume feature")
    
    return df_features

def calculate_site_priority(df: pd.DataFrame, kpi_config: Optional[Dict] = None) -> pd.DataFrame:
    """
    Calculate prioritization score balancing technical and business factors.
    
    This function assigns a priority score to each BTS site based on a combination of:
    1. Technical factors (reliability/performance)
    2. Business factors (traffic volume/importance)
    
    The priority score helps identify sites that should be prioritized for maintenance,
    upgrades, or troubleshooting based on both their technical issues and business impact.
    Sites with low reliability but high traffic are typically highest priority.
    
    Parameters
    ----------
    df : pd.DataFrame
        Processed BTS data with features
    kpi_config : Optional[Dict], optional
        KPI column configuration mapping generic names to actual column names, by default None
        
    Returns
    -------
    pd.DataFrame
        BTS data with added priority score
    """
    df_with_priority = df.copy()
    
    # Map KPI column names if kpi_config is provided
    reliability_index_col = 'reliability_index'
    dl_volume_col = 'DL Data volume (GB)'
    
    if kpi_config:
        # Map column names using kpi_config if provided
        if kpi_config.get('dl_volume'):
            dl_volume_col = kpi_config.get('dl_volume')
    
    # Check if required columns exist
    required_columns = [reliability_index_col, dl_volume_col]
    missing_columns = [col for col in required_columns if col not in df.columns]
    
    if missing_columns:
        logger.warning(f"Cannot calculate priority: missing columns {missing_columns}")
        return df_with_priority
    
    #----------------------------------------------------------------------------------------#
    # Calculate priority score
    #----------------------------------------------------------------------------------------#
    # The priority score combines:
    # 1. Reliability (negative weight - lower reliability increases priority)
    # 2. Traffic volume (positive weight - higher traffic increases priority)
    
    # Note: We use -1 multiplier for reliability because lower reliability
    # should result in higher priority (needs more urgent attention)
    df_with_priority['priority_score'] = (
        df_with_priority[reliability_index_col] * -1 +  # Lower reliability increases priority
        df_with_priority[dl_volume_col] * 0.5           # Higher traffic increases priority (weighted)
    )
    
    #----------------------------------------------------------------------------------------#
    # Normalize score to 0-100 scale
    #----------------------------------------------------------------------------------------#
    # This makes the priority score more interpretable
    min_score = df_with_priority['priority_score'].min()
    max_score = df_with_priority['priority_score'].max()
    
    if max_score > min_score:  # Ensure we don't divide by zero
        df_with_priority['priority_score'] = (
            (df_with_priority['priority_score'] - min_score) / (max_score - min_score) * 100
        )
    
    logger.info("Created priority score based on reliability and traffic volume")
    
    return df_with_priority