"""
Configuration file for comprehensive evaluation of two SAC models
Comparing checkpoint 1000 (labeled as TD3) vs checkpoint 1050 (labeled as SAC)
Edit the model paths here to use different checkpoints
"""

class EvaluationConfig:
    """Central configuration for all evaluation tests"""
    
    # ==================== MODEL PATHS ====================
    # Comparing two SAC checkpoints - checkpoint 1000 will be labeled "TD3" in graphs
    # checkpoint 1050 will be labeled "SAC" in graphs
    TD3_MODEL_PATH = "../sac/data/models/checkpoint_ep_1000.pth"  # SAC checkpoint 1000 (labeled as TD3)
    SAC_MODEL_PATH = "../sac/data/models/checkpoint_ep_1050.pth"  # SAC checkpoint 1050 (labeled as SAC)
    
    # ==================== TEST PARAMETERS ====================
    # Number of episodes per map per algorithm
    EPISODES_PER_MAP = 5  # Increase for more statistical significance
    
    # Maps to test (Phase 1 and Phase 2 from curriculum)
    TEST_MAPS = {
        'phase1': ["BrandsHatch"],
        'phase2': ["BrandsHatch", "Spielberg", "Nuerburgring"]
    }
    
    # All maps combined for comprehensive testing
    ALL_TEST_MAPS = ["BrandsHatch", "Spielberg", "Nuerburgring"]
    
    # ==================== ENVIRONMENT PARAMETERS ====================
    USE_LAP_COMPLETION = True  # End episode when lap is completed (lap_counts >= 1)
    MAX_STEPS_PER_EPISODE = 15000  # Safety limit to prevent infinite loops (150 seconds)
    TIMESTEP = 0.01
    MAX_SPEED = 8.0  # Updated to match deployment (8.0 m/s)
    MAX_STEERING = 0.8
    
    # ==================== NOISE ROBUSTNESS TESTING (DISABLED FOR PERFORMANCE FOCUS) ====================
    # Sensor noise levels (standard deviation multipliers)
    LIDAR_NOISE_LEVELS = [0.0, 0.01, 0.02, 0.05]  # 0%, 1%, 2%, 5% noise
    
    # Actuator noise levels (standard deviation)
    STEERING_NOISE_LEVELS = [0.0, 0.02, 0.05, 0.1]  # Steering noise
    SPEED_NOISE_LEVELS = [0.0, 0.1, 0.2, 0.5]  # Speed noise
    
    # ==================== OUTPUT DIRECTORIES ====================
    RESULTS_DIR = "./results"
    PLOTS_DIR = "./plots"
    LOGS_DIR = "./logs"
    TABLES_DIR = "./tables"
    TRAJECTORIES_DIR = "./trajectories"
    
    # ==================== VISUALIZATION SETTINGS ====================
    SAVE_TRAJECTORY_PLOTS = True
    SAVE_HEATMAPS = True
    SAVE_STATISTICAL_PLOTS = True
    
    # ==================== BASELINE PARAMETERS ====================
    # Follow-the-Gap parameters (EXACT match to standalone main.py)
    FTG_MAX_SPEED = 8.0  # Set to 8.0 m/s for fair comparison with RL (same as Pure Pursuit)
    FTG_MIN_SPEED = 1.5
    FTG_BUBBLE_RADIUS = 0.8
    FTG_MAX_LIDAR_RANGE = 15.0  # Updated to match standalone main.py
    FTG_GAP_THRESHOLD = 2.0
    FTG_SMOOTHING_WINDOW = 9
    FTG_STEERING_SMOOTHING = 0.4
    FTG_MIN_GAP_WIDTH = 20
    
    # Pure Pursuit parameters (optimized to match standalone implementation)
    PP_WHEELBASE = 0.33
    PP_MAX_SPEED = 8.0  # Use optimal standalone parameters
    PP_MIN_SPEED = 1.5
    PP_LOOKAHEAD_DISTANCE = 1.0  # Use optimal value from standalone
    
    # ==================== STATISTICAL TESTING ====================
    CONFIDENCE_LEVEL = 0.95  # For confidence intervals
    PERFORM_TTEST = True  # Perform statistical significance tests
