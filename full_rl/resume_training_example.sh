#!/bin/bash
# Example: Resume Training from Best Checkpoint
# This script shows how to resume training from a saved checkpoint

echo "=========================================="
echo "Resume Training Example"
echo "=========================================="
echo ""

# Example 1: Resume SAC training from best checkpoint
echo "Example 1: Resume SAC from best checkpoint"
echo ""
echo "Step 1: Check available checkpoints"
ls -lh sac/data/models/*.pth 2>/dev/null || echo "No checkpoints found in sac/data/models/"
echo ""

echo "Step 2: Edit sac/config.py"
echo "Change: LOAD_MODEL = None"
echo "To:     LOAD_MODEL = './data/models/best_checkpoint.pth'"
echo ""

echo "Step 3: Run training"
echo "cd sac && python3 main.py"
echo ""
echo "=========================================="
echo ""

# Example 2: Resume TD3 training from specific episode
echo "Example 2: Resume TD3 from episode 500"
echo ""
echo "Step 1: Check available checkpoints"
ls -lh td3/data/models/*.pth 2>/dev/null || echo "No checkpoints found in td3/data/models/"
echo ""

echo "Step 2: Edit td3/config.py"
echo "Change: LOAD_MODEL = None"
echo "To:     LOAD_MODEL = './data/models/checkpoint_ep_500.pth'"
echo ""

echo "Step 3: Run training"
echo "cd td3 && python3 main.py"
echo ""
echo "=========================================="
echo ""

# Example 3: Start fresh training
echo "Example 3: Start fresh (default)"
echo ""
echo "In config.py, ensure:"
echo "LOAD_MODEL = None"
echo ""
echo "This will start training from scratch with random initialization"
echo ""
echo "=========================================="
