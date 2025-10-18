class Config:
    ENV_NAME = "f110-v0"
    MAP_NAME = "Austin"  # Defau/starting map
    MAX_EPISODES = 1000
    MAX_STEPS = 3_000_000

    MAX_SPEED = 8.0  # Reduced from 10.0 to 8.0 for better cornering control

    # Map curriculum configuration (episodes count after exploration warmup)
    MAP_CURRICULUM = {

        # Phase 1: IMS map only
        'phase1_episodes': 100,  # Episodes 201-400 (200 episodes total)
        'phase1_maps': ["IMS"],
        'phase1_rotation_interval': 100,  # Single map for entire phase
        
        # Phase 2: Austin map only
        'phase2_episodes': 1000,  # Episodes 401-600 (200 episodes total)
        'phase2_maps': ["Austin"],
        'phase2_rotation_interval': 1000,  # Single map for entire phase
        
        # Phase 3: Rotate across multiple maps every 10 episodes
        'phase3_episodes': 700,  # Episodes 601-900 (300 episodes total)
        'phase3_maps': ["Austin", "Nuerburgring", "Silverstone", "Catalunya"],
        'phase3_rotation_interval': 10,  # Switch map every 10 episodes
        
        # Phase 4: Random sampling from all maps
        'phase4_episodes': float('inf'),  # Episodes 901+ (unlimited)
        'phase4_maps': ["Austin", "Nuerburgring", "Silverstone", "Catalunya", "YasMarina", "Sepang"],
    }

    # Discounting / target network
    GAMMA = 0.99
    TAU = 0.005          # soft update, keeps target stable

    # Learning rates
    ACTOR_LR = 1e-4      # slower actor learning for stability
    CRITIC_LR = 5e-4     # slightly lower than default to reduce Q-value explosions

    # TD3 noise
    POLICY_NOISE = 0.2   # standard exploration
    NOISE_CLIP = 0.3     # slightly tighter than standard to avoid huge perturbations
    POLICY_FREQ = 2      # update actor every 2 critic updates (default TD3)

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
        'min_lap_distance': 1200.0,    # Minimum distance to travel (meters)
        'return_threshold': 25.0,      # Maximum distance from start for completion (meters)
        'min_progress': 0.8,           # Minimum track progress required (80%)
    }
    
    # Reward function selection
    USE_MINIMAL_REWARD = True  # True = minimal reward, False = complex reward
