"""
Test script for RL speed-only neural network
"""
import numpy as np
import torch
from model import Actor, Critic
from td3 import TD3
from buffer import ReplayBuffer
from config import Config

def test_speed_only_network():
    """Test that the modified network only outputs speed"""
    
    # Parameters
    state_dim = 10
    action_dim = 1  # Only speed
    max_action = 8.0
    batch_size = 32
    
    print("Testing Speed-Only RL Network...")
    print("=" * 40)
    
    # Test Actor
    print("1. Testing Actor (Speed Output Only)")
    actor = Actor(state_dim, action_dim, max_action)
    
    # Create dummy state
    dummy_state = torch.randn(batch_size, state_dim)
    
    # Get action
    with torch.no_grad():
        action = actor(dummy_state)
    
    print(f"   Input state shape: {dummy_state.shape}")
    print(f"   Output action shape: {action.shape}")
    print(f"   Expected shape: ({batch_size}, 1)")
    print(f"   Action range: [{action.min():.3f}, {action.max():.3f}]")
    print(f"   Expected range: [0, {max_action}]")
    
    assert action.shape == (batch_size, action_dim), f"Wrong action shape: {action.shape}"
    assert action.min() >= 0, f"Speed should be non-negative, got min: {action.min()}"
    assert action.max() <= max_action, f"Speed should be <= {max_action}, got max: {action.max()}"
    print("   ✓ Actor test passed!")
    
    # Test Critic  
    print("\n2. Testing Critic")
    critic = Critic(state_dim, action_dim)
    
    with torch.no_grad():
        q1, q2 = critic(dummy_state, action)
        q1_single = critic.Q1(dummy_state, action)
    
    print(f"   Q1 shape: {q1.shape}")
    print(f"   Q2 shape: {q2.shape}")
    print(f"   Q1 single shape: {q1_single.shape}")
    print(f"   Expected shape: ({batch_size}, 1)")
    
    assert q1.shape == (batch_size, 1), f"Wrong Q1 shape: {q1.shape}"
    assert q2.shape == (batch_size, 1), f"Wrong Q2 shape: {q2.shape}"
    assert q1_single.shape == (batch_size, 1), f"Wrong Q1_single shape: {q1_single.shape}"
    print("   ✓ Critic test passed!")
    
    # Test TD3 Agent
    print("\n3. Testing TD3 Agent")
    agent = TD3(state_dim, action_dim, max_action)
    
    # Test action selection
    single_state = np.random.randn(state_dim)
    selected_action = agent.select_action(single_state)
    
    print(f"   Single state shape: {single_state.shape}")
    print(f"   Selected action shape: {selected_action.shape}")
    print(f"   Selected action value: {selected_action[0]:.3f}")
    print(f"   Expected shape: (1,)")
    
    assert selected_action.shape == (action_dim,), f"Wrong selected action shape: {selected_action.shape}"
    assert 0 <= selected_action[0] <= max_action, f"Action out of range: {selected_action[0]}"
    print("   ✓ TD3 agent test passed!")
    
    # Test Replay Buffer
    print("\n4. Testing Replay Buffer")
    buffer = ReplayBuffer(state_dim, action_dim, 1000)
    
    # Add some dummy transitions
    for i in range(100):
        state = np.random.randn(state_dim)
        action = np.random.uniform(0, max_action, action_dim)
        next_state = np.random.randn(state_dim)
        reward = np.random.randn()
        done = np.random.choice([0, 1])
        
        buffer.add(state, action, next_state, reward, done)
    
    # Sample batch
    states, actions, next_states, rewards, dones = buffer.sample(batch_size)
    
    print(f"   Buffer size: {buffer.size}")
    print(f"   Sampled states shape: {states.shape}")
    print(f"   Sampled actions shape: {actions.shape}")
    print(f"   Action range in batch: [{actions.min():.3f}, {actions.max():.3f}]")
    
    assert states.shape == (batch_size, state_dim), f"Wrong states shape: {states.shape}"
    assert actions.shape == (batch_size, action_dim), f"Wrong actions shape: {actions.shape}"
    print("   ✓ Replay buffer test passed!")
    
    # Test Training Step
    print("\n5. Testing Training Step")
    try:
        agent.train(buffer, batch_size)
        print("   ✓ Training step completed successfully!")
    except Exception as e:
        print(f"   ✗ Training step failed: {e}")
        raise
    
    print("\n" + "=" * 40)
    print("🎉 All tests passed! Your speed-only RL network is ready!")
    print("=" * 40)
    
    return agent

def demo_speed_control():
    """Demo the speed control in action"""
    print("\n🚗 Demo: Speed Control Simulation")
    print("=" * 40)
    
    state_dim = 10
    action_dim = 1
    max_action = 8.0
    
    agent = TD3(state_dim, action_dim, max_action)
    
    # Simulate different driving scenarios
    scenarios = [
        ("Straight road, low speed", [1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 5.0, 0.0, 2.0, 2.0]),
        ("Curved road, medium speed", [2.0, 1.0, 0.5, 4.0, 1.0, 0.2, 3.0, 0.3, 4.0, 3.5]),
        ("Sharp turn, high speed", [3.0, 2.0, 1.0, 6.0, 2.0, 0.8, 2.0, 0.8, 6.0, 5.5]),
        ("Long straight, optimal", [5.0, 0.0, 0.0, 5.0, 0.0, 0.0, 10.0, 0.0, 5.0, 5.0]),
    ]
    
    for scenario_name, state in scenarios:
        state_array = np.array(state)
        predicted_speed = agent.select_action(state_array)[0]
        
        print(f"   {scenario_name:<25}: Speed = {predicted_speed:.2f} m/s")
    
    print("=" * 40)

if __name__ == "__main__":
    # Run tests
    agent = test_speed_only_network()
    
    # Run demo
    demo_speed_control()
    
    print("\n📝 Next steps:")
    print("1. Install f110_gym if not already installed")
    print("2. Run: python main_rl.py (for RL training)")
    print("3. Or run: python main.py (for original pure pursuit)")
    print("4. Adjust hyperparameters in config.py as needed")
