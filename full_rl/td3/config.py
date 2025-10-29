class Config:
    ENV_NAME = "f110-v0"
    MAP_NAME = "BrandsHatch"  # Defau/starting map
    MAX_EPISODES = 1000
    MAX_STEPS = 4_000_000

    MAX_SPEED = 8.0  # Increased from 6.0 m/s - higher speed target for faster lap times
    
    # Reproducibility
    SEED = 42  # Set to None for random seed
    '''
    Random seed for reproducibility
    42 was shit
    '''
    
    # Model loading (resume training)
    LOAD_MODEL = "./data/models/best_checkpoint.pth"  # Loading peak performance checkpoint (episode ~290)
    
    # Reward function selection and tuning
    REWARD_FUNCTION = "research"  # Options: "paper_style", "balanced", "hybrid_lidar", "normalized", "enhanced", "research"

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

    # Discounting / target network
    GAMMA = 0.99
    TAU = 0.015           # data-driven: no Q-drift detected, keep current

    # Learning rates (DATA-DRIVEN PRESCRIPTION - Episode 400 analysis)
    ACTOR_LR = 1e-4      # INCREASED: actor learning stagnated (trend -0.16 → +0.003)
    CRITIC_LR = 3e-4     # INCREASED: critic loss elevated (0.0375), TD error high (0.121)
    
    # History: tau 0.01→0.015→0.005→0.015, criticlr 7e-4→3e-4→2e-4→3e-4, actorlr 1e-4→5e-5→7e-5→1e-4

    # TD3 noise
    POLICY_NOISE = 0.2   # standard exploration
    NOISE_CLIP = 0.3     # slightly tighter than standard to avoid huge perturbations
    POLICY_FREQ = 3      # INCREASED: delay actor updates, let critic converge first (was 2)

    # Replay buffer
    BUFFER_SIZE = int(5e5)    # 500k transitions
    BATCH_SIZE = 256           # large enough for stable gradient estimates
    START_TIMESTEPS = 25_000   # random warmup before learning starts

    # Exploration caps
    EXPLORATION_STEERING_LIMIT = 0.8  # max steering perturbation
    PHASE1_STEPS = 2_000_000          # first training phase

    # Prioritized replay / elite
    PER_ELITE_FRAC = 0.03  # use 3% elite fraction
    PER_ALPHA = 0.6        # priority exponent (how strongly to prioritize high TD error)
    PER_BETA_START = 0.4   # initial importance sampling weight
    PER_BETA_INC = 0.001   # gradual beta increase
    PER_EPSILON = 0.01     # small epsilon to avoid zero priorities

    # Optional caps
    MAX_TD_ERROR = 100.0    # cap TD error in priority updates
    MAX_IS_WEIGHT = 10.0    # cap importance sampling weight

    # Lap completion parameters (improved system)
    LAP_COMPLETION = {
        'min_lap_distance': 250.0,     # Minimum distance to travel (meters) - tracks are ~320-360m
        'return_threshold': 25.0,      # Maximum distance from start for completion (meters)
        'min_progress': 0.8,           # Minimum track progress required (80%)
    }
