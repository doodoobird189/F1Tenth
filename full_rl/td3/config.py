class Config:
    ENV_NAME = "f110-v0"
    MAP_NAME = "BrandsHatch"  # Default/starting map
    MAX_EPISODES = 1000
    MAX_STEPS = 4_000_000

    MAX_SPEED = 8.0  # Increased from 6.0 m/s - higher speed target for faster lap times
    
    # Reproducibility
    SEED = 42  # Set to None for random seed
    
    # Model loading (resume training)
    LOAD_MODEL = None  # Set to checkpoint path to resume training
    
    # Reward function selection and tuning
    REWARD_FUNCTION = "research"  # Options: "paper_style", "balanced", "hybrid_lidar", "normalized", "enhanced", "research"

    # 🔧 REWARD SCALING (Critical for critic learning!)
    # Problem: Small rewards ([0.05, 0.15]) → small Q-values ([3, 8]) → vanishing gradients
    # Solution: Scale by 5× → rewards ([0.25, 0.75]) → Q-values ([15, 40]) → meaningful gradients
    # This doesn't change reward proportions, just makes signals loud enough for neural network to learn
    REWARD_SCALE = 5.0  # Multiply all rewards by this factor (default: 5.0)

    # Smoothness penalty tuning (only affects balanced reward)
    SMOOTHNESS_LAMBDA = 0.1  # Default 0.1. Lower = allow more aggressive steering (0.05-0.02), Higher = force smoother (0.15-0.2)
    
    # ============================================
    # DEPRECATED: Old map curriculum (NOT USED)
    # Now using AdaptiveCurriculum class in main.py
    # These settings are kept for backward compatibility only
    # ============================================
    # Map curriculum configuration (episodes count after exploration warmup)
    MAP_CURRICULUM = {
        # Phase 1: BrandsHatch map only
        'phase1_episodes': 200,  # Episodes 1-200 (200 episodes total)
        'phase1_maps': ["BrandsHatch"],
        'phase1_rotation_interval': 200,  # Single map for entire phase

        # Phase 2: Rotate across multiple maps every 10 episodes
        'phase2_episodes': 800,  # Episodes 201-900 (700 episodes total)
        'phase2_maps': ["BrandsHatch", "Oschersleben", "Nuerburgring"],
        'phase2_rotation_interval': 10,  # Switch map every 10 episodes

        # Phase 3: Random sampling from all maps
        'phase3_episodes': float('inf'),  # Episodes 2701+ (unlimited)
        'phase3_maps': ["BrandsHatch", "Oschersleben", "Nuerburgring"],
    }

    # ==================================================================
    # F1TENTH-OPTIMIZED HYPERPARAMETERS
    # ==================================================================
    # Rationale:
    # - High-dimensional state (727D: 720 LiDAR + 7 dynamics)
    # - Fast, unforgiving dynamics (one mistake = crash)
    # - Sparse negative rewards (crashes) + dense positive (progress)
    # - Multi-map curriculum requires adaptive learning
    #
    # Adjustments from paper defaults (MuJoCo-optimized):
    # - TAU: 0.005 → 0.01 (2× faster target updates for racing adaptation)
    # - ACTOR_LR: 3e-4 → 1e-4 (conservative for stable policy)
    # - CRITIC_LR: 3e-4 → 3e-4 (kept standard for fast Q-learning)
    # ==================================================================

    # Discounting / target network
    GAMMA = 0.995         # Slightly higher than standard (0.99) for longer horizon in racing
    TAU = 0.003           # REDUCED from 0.005 - even more conservative target updates for map 3 stability

    # Learning rates (F1TENTH-optimized - ULTRA CONSERVATIVE for map curriculum)
    ACTOR_LR = 3e-5       # REDUCED from 5e-5 - ultra conservative for hard map stability
    CRITIC_LR = 1e-4      # Kept at 1e-4 (3:1 ratio with actor)

    # TD3 target policy smoothing (INCREASED for hard map robustness)
    POLICY_NOISE = 0.3    # INCREASED from 0.2 - more regularization on target policy
    NOISE_CLIP = 0.6      # INCREASED from 0.5 - allow more smoothing range
    POLICY_FREQ = 6       # INCREASED from 4 to 6 - even more critic stabilization time

    # Replay buffer
    BUFFER_SIZE = int(5e5)    # 500k transitions
    BATCH_SIZE = 128           # REDUCED from 256 - smaller batches for more conservative updates on hard maps
    START_TIMESTEPS = 25_000   # Random warmup before learning starts

    # Exploration caps
    EXPLORATION_STEERING_LIMIT = 0.8  # Max steering perturbation
    PHASE1_STEPS = 2_000_000          # First training phase

    # Prioritized replay / elite
    PER_ELITE_FRAC = 0.03  # Use 3% elite fraction
    PER_ALPHA = 0.6        # Priority exponent (how strongly to prioritize high TD error)
    PER_BETA_START = 0.4   # Initial importance sampling weight
    PER_BETA_INC = 0.001   # Gradual beta increase
    PER_EPSILON = 0.01     # Small epsilon to avoid zero priorities

    # Optional caps
    MAX_TD_ERROR = 100.0    # Cap TD error in priority updates
    MAX_IS_WEIGHT = 10.0    # Cap importance sampling weight

    # Lap completion parameters (improved system)
    LAP_COMPLETION = {
        'min_lap_distance': 250.0,     # Minimum distance to travel (meters) - tracks are ~320-360m
        'return_threshold': 25.0,      # Maximum distance from start for completion (meters)
        'min_progress': 0.8,           # Minimum track progress required (80%)
    }
