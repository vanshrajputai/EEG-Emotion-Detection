import os
import pandas as pd
import scipy.io as sio
import numpy as np
import re

# --- Configuration ---
DATA_DIR = 'Clean_Cliped/' # Clean_Cliped
MAT_VARIABLE_NAME = None # Set to None to auto-detect

# --- Main Script ---
print("Starting EEG data processing...")

# List to hold all the processed data
all_data_list = []

# Get a list of all .mat files in the directory
try:
    file_list = [f for f in os.listdir(DATA_DIR) if f.endswith('.mat')]
    if not file_list:
        print(f"Error: No .mat files found in '{DATA_DIR}'. Please check the path.")
        exit()
except FileNotFoundError:
    print(f"Error: The directory '{DATA_DIR}' was not found. Please check the path.")
    exit()

print(f"Found {len(file_list)} files to process.")

# Process each file
for i, filename in enumerate(file_list):
    print(f"Processing file {i+1}/{len(file_list)}: {filename}")

    # --- 1. Extract Labels from Filename ---
    match = re.search(r'sub(\d+)t\d+([HSF])', filename)
    if not match:
        print(f"  - Warning: Could not parse subject and emotion from '{filename}'. Skipping.")
        continue
        

    subject_id = int(match.group(1))
    emotion_code = match.group(2)
    
    # Map the emotion code to a full label
    emotion_map = {'H': 'Happy', 'S': 'Sad', 'F': 'Fear'}
    emotion = emotion_map.get(emotion_code, 'Unknown')

    # --- 2. Load the .mat file ---
    file_path = os.path.join(DATA_DIR, filename)
    try:
        mat_contents = sio.loadmat(file_path)
    except Exception as e:
        print(f"  - Error loading file {filename}: {e}. Skipping.")
        continue

    # --- 3. Find the EEG Data Variable ---
    if MAT_VARIABLE_NAME is None:
        # Auto-detection logic for the first file
        # We assume the data is the variable with the largest numerical array
        best_key = None
        max_size = 0
        for key, value in mat_contents.items():
            if isinstance(value, np.ndarray) and value.ndim > 1: # It's a numerical array
                if value.size > max_size:
                    max_size = value.size
                    best_key = key
        if best_key:
            MAT_VARIABLE_NAME = best_key
            print(f"Auto-detected EEG data variable as: '{MAT_VARIABLE_NAME}'")
        else:
            print(f"Error: Could not automatically find the data variable in {filename}.")
            print("Please inspect the .mat file and set the 'MAT_VARIABLE_NAME' manually.")
            print("Variables found:", list(mat_contents.keys()))
            exit()
            
    if MAT_VARIABLE_NAME not in mat_contents:
        print(f"  - Error: Variable '{MAT_VARIABLE_NAME}' not found in {filename}. Skipping.")
        print(f"    Available variables: {list(mat_contents.keys())}")
        continue

    eeg_data = mat_contents[MAT_VARIABLE_NAME]

    # --- 4. Format Data (Ensure samples are rows and channels are columns) ---
    # The dataset description implies 32 channels. Let's ensure columns = 32.
    if eeg_data.shape[0] == 32:
        eeg_data = eeg_data.T # Transpose if channels are in rows
        
    if eeg_data.shape[1] != 32:
        print(f"  - Warning: Expected 32 channels, but found {eeg_data.shape[1]} in {filename}. Skipping.")
        continue

    # --- 5. Create a DataFrame for the current file ---
    temp_df = pd.DataFrame(eeg_data, columns=[f'ch_{i+1}' for i in range(32)])
    temp_df['subject_id'] = subject_id
    temp_df['emotion'] = emotion
    
    all_data_list.append(temp_df)

# --- 6. Combine all data and save to CSV ---
if all_data_list:
    print("Combining all dataframes...")
    final_df = pd.concat(all_data_list, ignore_index=True)
    
    # Reorder columns to have labels first
    cols = ['subject_id', 'emotion'] + [f'ch_{i+1}' for i in range(32)]
    final_df = final_df[cols]
    
    output_filename = 'eeg_emotion_dataset.csv'
    final_df.to_csv(output_filename, index=False)
    print(f"Success! All data has been combined and saved to '{output_filename}'")
    print("Final dataset shape:", final_df.shape)
else:
    print("No data was processed. The final CSV was not created.")