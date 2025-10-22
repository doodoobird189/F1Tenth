#!/bin/bash
# Quick Start Script for Comprehensive F1TENTH Evaluation

echo "=========================================="
echo "F1TENTH Comprehensive Evaluation Suite"
echo "=========================================="
echo ""

# Check if we're in the right directory
if [ ! -f "config_eval.py" ]; then
    echo "❌ Error: Please run this script from the comprehensive_evaluation directory"
    exit 1
fi

# Create output directories
echo "📁 Creating output directories..."
mkdir -p results plots tables logs trajectories

echo "✅ Directories created"
echo ""

# Check Python environment
echo "🐍 Checking Python environment..."
if ! python3 -c "import torch; import numpy; import pandas; import matplotlib" 2>/dev/null; then
    echo "⚠️ Warning: Some required packages may be missing"
    echo "   Please ensure you have: torch, numpy, pandas, matplotlib, scipy, seaborn"
fi

echo ""
echo "=========================================="
echo "Configuration"
echo "=========================================="
echo "TD3 Model: $(grep 'TD3_MODEL_PATH' config_eval.py | cut -d'=' -f2 | tr -d ' \"')"
echo "SAC Model: $(grep 'SAC_MODEL_PATH' config_eval.py | cut -d'=' -f2 | tr -d ' \"')"
echo "Episodes per map: $(grep 'EPISODES_PER_MAP' config_eval.py | grep -v '#' | head -1 | cut -d'=' -f2 | tr -d ' ')"
echo ""

echo "=========================================="
echo "Available Commands"
echo "=========================================="
echo ""
echo "1. Run ALL tests (comprehensive):"
echo "   python3 run_all_tests.py"
echo ""
echo "2. Run individual tests:"
echo "   python3 run_all_tests.py --test 1    # Performance metrics only"
echo "   python3 run_all_tests.py --test 2    # Robustness tests only"
echo "   python3 run_all_tests.py --test 3    # Visualization only"
echo ""
echo "3. Quick test (fewer episodes):"
echo "   python3 run_all_tests.py --episodes 3"
echo ""
echo "4. Run specific test files:"
echo "   python3 test1_performance.py"
echo "   python3 test2_robustness.py"
echo ""

# Ask if user wants to run tests now
read -p "Would you like to run ALL tests now? (y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo ""
    echo "🚀 Starting comprehensive evaluation..."
    echo ""
    python3 run_all_tests.py
else
    echo ""
    echo "ℹ️ Run 'python3 run_all_tests.py' when you're ready to start testing"
    echo ""
fi

echo ""
echo "=========================================="
echo "📚 For more information, see README.md"
echo "=========================================="
