#!/usr/bin/env python3
"""
Architecture Diagram Viewer
Opens the generated neural network architecture diagrams for viewing.
"""

import os
import subprocess
import sys

def view_architectures():
    """Open the generated architecture diagrams"""
    
    print("🖼️ SAC Neural Network Architecture Diagrams")
    print("=" * 50)
    
    # Check which files exist
    diagrams = [
        ('sac_actor_architecture.png', '🎭 Actor Network (Deterministic Forward)'),
        ('sac_actor_sampling_architecture.png', '🎲 Actor Network (Stochastic Sampling)'), 
        ('sac_critic_architecture.png', '🔍 Critic Network (Q1 Branch)'),
    ]
    
    available_diagrams = []
    for filename, description in diagrams:
        if os.path.exists(filename):
            available_diagrams.append((filename, description))
            print(f"✅ {description}")
            print(f"   File: {filename}")
        else:
            print(f"❌ {description}")
            print(f"   File: {filename} (not found)")
    
    if not available_diagrams:
        print("❌ No architecture diagrams found!")
        print("   Run 'python3 visualize_architecture.py' first to generate them.")
        return
    
    print(f"\n📊 Architecture Summary:")
    print(f"   • Total SAC Parameters: 1,745,154")
    print(f"   • Actor Parameters: 587,330")  
    print(f"   • Critic Parameters: 1,157,824")
    print(f"   • Model Size: ~6.7 MB")
    
    print(f"\n🏗️ Key Features:")
    print(f"   • 3-Channel LiDAR: distance + angle + gradient")
    print(f"   • Rich Spatial Features: 2048 conv features")
    print(f"   • Enhanced Dynamics: 48-dim with LayerNorm")
    print(f"   • Robust Networks: 256→128 fusion layers")
    
    # Try to open diagrams with default image viewer
    print(f"\n🖼️ Opening Architecture Diagrams...")
    
    for filename, description in available_diagrams:
        print(f"   Opening: {description}")
        
        # Try different methods to open the image
        if sys.platform.startswith('linux'):
            try:
                subprocess.run(['xdg-open', filename], check=True)
                print(f"   ✅ Opened {filename}")
            except (subprocess.CalledProcessError, FileNotFoundError):
                try:
                    subprocess.run(['eog', filename], check=True)  # GNOME Image Viewer
                    print(f"   ✅ Opened {filename} with eog")
                except (subprocess.CalledProcessError, FileNotFoundError):
                    try:
                        subprocess.run(['feh', filename], check=True)  # Lightweight viewer
                        print(f"   ✅ Opened {filename} with feh")
                    except (subprocess.CalledProcessError, FileNotFoundError):
                        print(f"   ⚠ Could not open {filename} automatically")
                        print(f"      You can view it manually with any image viewer")
        
        elif sys.platform == 'darwin':  # macOS
            try:
                subprocess.run(['open', filename], check=True)
                print(f"   ✅ Opened {filename}")
            except subprocess.CalledProcessError:
                print(f"   ⚠ Could not open {filename} automatically")
        
        elif sys.platform.startswith('win'):  # Windows
            try:
                os.startfile(filename)
                print(f"   ✅ Opened {filename}")
            except OSError:
                print(f"   ⚠ Could not open {filename} automatically")
    
    print(f"\n📄 Additional Files:")
    if os.path.exists('sac_architecture_summary.md'):
        print(f"   • sac_architecture_summary.md: Detailed text description")
    
    # Show PDF files too
    pdf_files = [f for f in os.listdir('.') if f.endswith('.pdf') and 'architecture' in f]
    if pdf_files:
        print(f"   • PDF versions available for high-quality printing:")
        for pdf in pdf_files:
            print(f"     - {pdf}")
    
    print(f"\n💡 Diagram Interpretation Guide:")
    print(f"   • Blue boxes: Input tensors and activations")
    print(f"   • Green boxes: Neural network operations (Linear, Conv1d, etc.)")
    print(f"   • Yellow boxes: Mathematical operations (add, mul, etc.)")
    print(f"   • Red boxes: Output tensors")
    print(f"   • Arrows: Data flow direction")
    
    print(f"\n🔍 Key Components to Look For:")
    print(f"   • LiDAR Conv Layers: 3→24→48→64 channels")
    print(f"   • Adaptive Pooling: 128→64→32 spatial preservation")
    print(f"   • Dynamics Processing: LayerNorm + 48-dim MLPs")
    print(f"   • Action Scaling: Tanh + custom scaling for steering/speed")
    print(f"   • Twin Critics: Identical Q1/Q2 networks for stability")

if __name__ == "__main__":
    view_architectures()
