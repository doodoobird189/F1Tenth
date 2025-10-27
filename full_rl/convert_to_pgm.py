from PIL import Image
import os
import numpy as np
import yaml

def convert_png_to_pgm(png_folder, pgm_folder, invert_colors=False, validate=True):
    """
    Convert PNG files to PGM format for ROS Gazebo testing.
    
    Args:
        png_folder: Path to folder containing PNG files
        pgm_folder: Path to output folder for PGM files
        invert_colors: Whether to invert colors (black<->white)
        validate: Whether to validate the conversion
    """
    os.makedirs(pgm_folder, exist_ok=True)
    
    converted_files = []
    
    for filename in os.listdir(png_folder):
        if filename.endswith(".png"):
            png_path = os.path.join(png_folder, filename)
            pgm_path = os.path.join(pgm_folder, filename.replace(".png", ".pgm"))
            
            # Open PNG, convert to grayscale
            img = Image.open(png_path).convert("L")
            
            # Invert colors if requested (useful for occupancy grids)
            if invert_colors:
                img = Image.eval(img, lambda x: 255 - x)
            
            # Save as PGM
            img.save(pgm_path)
            
            # Validation
            if validate:
                original_array = np.array(Image.open(png_path).convert("L"))
                converted_array = np.array(Image.open(pgm_path))
                
                if invert_colors:
                    # Check if inversion worked correctly
                    expected_array = 255 - original_array
                    if np.array_equal(converted_array, expected_array):
                        print(f"✓ {filename}: Converted and inverted successfully")
                    else:
                        print(f"⚠ {filename}: Inversion may have issues")
                else:
                    # Check if conversion preserved data
                    if np.array_equal(converted_array, original_array):
                        print(f"✓ {filename}: Converted successfully (data preserved)")
                    else:
                        print(f"⚠ {filename}: Conversion changed pixel values")
            
            converted_files.append(pgm_path)
            
            # Create accompanying YAML file if one exists for the PNG
            yaml_path = os.path.join(png_folder, filename.replace(".png", ".yaml"))
            if os.path.exists(yaml_path):
                pgm_yaml_path = os.path.join(pgm_folder, filename.replace(".png", ".yaml"))
                with open(yaml_path, 'r') as f:
                    yaml_data = yaml.safe_load(f)
                
                # Update image reference to PGM
                yaml_data['image'] = filename.replace(".png", ".pgm")
                
                with open(pgm_yaml_path, 'w') as f:
                    yaml.dump(yaml_data, f, default_flow_style=False)
                print(f"✓ Created YAML file: {pgm_yaml_path}")
    
    return converted_files

# Main execution
if __name__ == "__main__":
    png_folder = "./f1tenth_gym/gym/f110_gym/envs/maps/BrandsHatch"
    pgm_folder = "./f1tenth_gym/gym/f110_gym/envs/maps/BrandsHatch"
    
    print("Converting PNG files to PGM for ROS Gazebo testing...")
    print(f"Source: {png_folder}")
    print(f"Destination: {pgm_folder}")
    print("-" * 50)
    
    converted_files = convert_png_to_pgm(
        png_folder=png_folder,
        pgm_folder=pgm_folder,
        invert_colors=False,  # Set to True if you need inverted occupancy grid
        validate=True
    )
    
    print("-" * 50)
    print(f"Conversion complete! {len(converted_files)} files converted.")
    print("\nConverted files:")
    for file in converted_files:
        print(f"  - {file}")
    
    print("\n🚀 Ready for ROS Gazebo testing!")
