# Hyperparameters for TD3 - SAFEGUARD VERSION
class Config:
    ENV_NAME = "f110-v0" 
    MAP_NAME = "Austin" 
    MAX_EPISODES = 1000
    MAX_STEPS = 4000000  
    GAMMA = 0.99
    TAU = 0.001          # More conservative target network updates
    ACTOR_LR = 1e-5      # Much more conservative actor learning
    CRITIC_LR = 2e-4     # More conservative critic learning  
    POLICY_NOISE = 0.1   # Reduced exploration noise
    NOISE_CLIP = 0.25    # Reduced noise clipping
    POLICY_FREQ = 3      # Less frequent actor updates
    BUFFER_SIZE = int(1e6)
    BATCH_SIZE = 256
    START_TIMESTEPS = 25000
    EXPLORATION_STEERING_LIMIT = 0.8
    PHASE1_STEPS = 3000000