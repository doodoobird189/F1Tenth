# Hyperparameters for TD3
class Config:
    ENV_NAME = "f110-v0" 
    MAP_NAME = "Austin" 
    MAX_EPISODES = 1000
    MAX_STEPS = 4000000  # Total steps for training
    GAMMA = 0.99
    TAU = 0.01       # Increased from 0.005 for more aggressive target updates
    ACTOR_LR = 1e-4    
    CRITIC_LR = 3e-4   # Reduced from 1e-3 to reduce gradient explosions
    POLICY_NOISE = 0.1
    NOISE_CLIP = 0.2
    POLICY_FREQ = 2
    BUFFER_SIZE = int(1e6)
    BATCH_SIZE = 256
    START_TIMESTEPS = 10000  # Reduced exploration steps to transition to policy sooner
    EXPLORATION_STEERING_LIMIT = 0.8
    PHASE1_STEPS = 3000000