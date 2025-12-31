import pandas as pd
import os
import numpy as np

# Base dataset folder containing all subject folders
dataset_folder = r'C:\Users\hkumar\Desktop\LSTM\Dataset'

# Threshold for stance phase detection (in Newtons)
threshold = 50

# Loop through each subject folder
for subject_folder in os.listdir(dataset_folder):
    subject_path = os.path.join(dataset_folder, subject_folder)
    
    # Ensure it is a directory
    if os.path.isdir(subject_path):
        print(f'Processing subject: {subject_folder}')
        
        # Output folder for cropped files inside each subject's folder
        cropped_folder = os.path.join(subject_path, 'Cropped_Data')
        os.makedirs(cropped_folder, exist_ok=True)
        
        # Loop through each file in the subject folder
        for filename in os.listdir(subject_path):
            if filename.startswith('t') and filename.endswith('_grf.csv'):
                file_path = os.path.join(subject_path, filename)
                df = pd.read_csv(file_path)

                # Initialize a list to store all detected stance phases
                stance_phases = []

                # Checking for stance phases in the 2nd and 5th columns
                for column_index in [1, 4]:  # 2nd column (index 1), 5th column (index 4)
                    if df.shape[1] > column_index:  # Ensure the column exists
                        col = df.iloc[:, column_index]
                        # Checking indices where the force exceeds the threshold
                        above_threshold = np.where(col > threshold)[0]
                        if len(above_threshold) > 0:
                            # Identify start and end indices for each continuous stance phase
                            start_idx = above_threshold[0]
                            end_idx = above_threshold[-1]
                            stance_phases.append((start_idx, end_idx))

                # If no stance phases detected, skip this file
                if not stance_phases:
                    print(f'File: {filename} has no stance phases detected (Force > {threshold}N).')
                    continue

                # Crop and save the current '_grf.csv' file
                cropped_data = [df.iloc[start_idx:end_idx + 1] for start_idx, end_idx in stance_phases]
                
                if cropped_data:
                    cropped_df = pd.concat(cropped_data, ignore_index=True)
                    output_filename = filename.replace('_grf.csv', '_crop_grf.csv')
                    output_path = os.path.join(cropped_folder, output_filename)
                    cropped_df.to_csv(output_path, index=False)
                    print(f'Cropped data saved for {filename} at {output_path}')

                # Process and crop related files based on detected stance phases
                base_name = filename.split('_grf')[0]
                related_files = [f'{base_name}_cop.csv', f'{base_name}_grfTorques.csv',
                                 f'{base_name}_id.csv', f'{base_name}_ik.csv']

                for related_file in related_files:
                    related_file_path = os.path.join(subject_path, related_file)
                    if os.path.exists(related_file_path):
                        related_df = pd.read_csv(related_file_path)
                        cropped_related_data = [related_df.iloc[start_idx:end_idx + 1] for start_idx, end_idx in stance_phases]
                        
                        if cropped_related_data:
                            cropped_related_df = pd.concat(cropped_related_data, ignore_index=True)
                            output_filename = related_file.replace(base_name, f"{base_name}_crop")
                            output_path = os.path.join(cropped_folder, output_filename)
                            cropped_related_df.to_csv(output_path, index=False)
                            print(f'Cropped data saved for {related_file} at {output_path}')
                    else:
                        print(f'Related file {related_file} not found.')

print("Processing completed for all subjects.")
