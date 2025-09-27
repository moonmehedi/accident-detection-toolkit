#!/usr/bin/env python3
"""
Script to run all motorcycle behavior analysis notebooks
Updates column names to match the actual dataset structure
"""

import os
import subprocess
import json

# Define the correct column mappings
COLUMN_MAPPING = {
    'collision_event': 'collision_detected',
    'collision_intensity': None,  # Not available in dataset
    'accel_x': 'ax_g',
    'accel_y': 'ay_g', 
    'accel_z': 'az_g',
    'gyro_x': 'gx_dps',
    'gyro_y': 'gy_dps',
    'gyro_z': 'gz_dps',
    'speed': 'speedMag'
}

def update_notebook_columns(notebook_path):
    """Update column names in a notebook file"""
    with open(notebook_path, 'r') as f:
        notebook = json.load(f)
    
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            for i, line in enumerate(cell['source']):
                # Update column references
                for old_col, new_col in COLUMN_MAPPING.items():
                    if new_col:
                        line = line.replace(f"'{old_col}'", f"'{new_col}'")
                        line = line.replace(f'"{old_col}"', f'"{new_col}"')
                        line = line.replace(f"['{old_col}']", f"['{new_col}']")
                        line = line.replace(f'["{old_col}"]', f'["{new_col}"]')
                    else:
                        # Remove references to unavailable columns
                        if 'collision_intensity' in line:
                            if 'max()' in line:
                                line = line.replace("collision_events['collision_intensity'].max()", "1.0")
                            elif 'collision_intensities' in line:
                                line = '# ' + line  # Comment out
                cell['source'][i] = line
    
    # Write back the updated notebook
    with open(notebook_path, 'w') as f:
        json.dump(notebook, f, indent=2)

# Update all notebooks
notebooks = [
    '/media/sda3/data/summaries/Normal_Riding_Analysis.ipynb',
    '/media/sda3/data/summaries/Reckless_Aggressive_Analysis.ipynb', 
    '/media/sda3/data/summaries/Zigzag_Weaving_Analysis.ipynb'
]

for notebook in notebooks:
    if os.path.exists(notebook):
        print(f"Updating {notebook}...")
        update_notebook_columns(notebook)
        print(f"Updated {notebook}")
    else:
        print(f"Notebook not found: {notebook}")

print("All notebooks updated!")
