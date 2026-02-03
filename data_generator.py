import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import os
import json

class StudentDataGenerator:
    def __init__(self, n_institutions=5, seed=42):
        self.n_institutions = n_institutions
        self.seed = seed
        np.random.seed(seed)
        
        # Define institution characteristics for non-IID data
        self.institution_profiles = {
            0: {"avg_grade": 75, "attendance_bias": 0.85, "study_hours_bias": 6, "parental_ed_bias": "bachelor"},
            1: {"avg_grade": 82, "attendance_bias": 0.92, "study_hours_bias": 8, "parental_ed_bias": "master"},
            2: {"avg_grade": 68, "attendance_bias": 0.75, "study_hours_bias": 4, "parental_ed_bias": "high_school"},
            3: {"avg_grade": 79, "attendance_bias": 0.88, "study_hours_bias": 7, "parental_ed_bias": "bachelor"},
            4: {"avg_grade": 85, "attendance_bias": 0.95, "study_hours_bias": 9, "parental_ed_bias": "phd"}
        }
        
    def generate_student_data(self, institution_id, n_students=1000):
        """Generate synthetic student data for a specific institution"""
        profile = self.institution_profiles[institution_id]
        
        # Set random seed for reproducibility per institution
        np.random.seed(self.seed + institution_id)
        
        data = []
        
        for i in range(n_students):
            student_id = f"inst_{institution_id}_student_{i:04d}"
            
            # Age (18-25)
            age = np.random.normal(20, 1.5)
            age = max(18, min(25, age))
            
            # Study hours (biased by institution)
            study_hours = np.random.normal(profile["study_hours_bias"], 2)
            study_hours = max(0, min(15, study_hours))
            
            # Previous grade (biased by institution)
            previous_grade = np.random.normal(profile["avg_grade"], 8)
            previous_grade = max(40, min(100, previous_grade))
            
            # Attendance rate (biased by institution)
            attendance_rate = np.random.beta(2, 1) * 0.3 + profile["attendance_bias"] * 0.7
            attendance_rate = max(0.1, min(1.0, attendance_rate))
            
            # Assignments submitted (correlated with attendance and study hours)
            base_assignments = 20
            assignment_completion = attendance_rate * 0.6 + (study_hours / 15) * 0.4
            assignments_submitted = int(base_assignments * assignment_completion + np.random.normal(0, 1))
            assignments_submitted = max(0, min(20, assignments_submitted))
            
            # Parental education (biased by institution)
            parental_education_options = ["high_school", "bachelor", "master", "phd"]
            if profile["parental_ed_bias"] == "high_school":
                parental_ed_weights = [0.6, 0.25, 0.1, 0.05]
            elif profile["parental_ed_bias"] == "bachelor":
                parental_ed_weights = [0.3, 0.4, 0.2, 0.1]
            elif profile["parental_ed_bias"] == "master":
                parental_ed_weights = [0.2, 0.3, 0.35, 0.15]
            else:  # phd
                parental_ed_weights = [0.1, 0.2, 0.4, 0.3]
                
            parental_education = np.random.choice(parental_education_options, p=parental_ed_weights)
            
            # Calculate final grade (target variable)
            # Complex relationship with some noise
            parental_ed_score = {"high_school": 0, "bachelor": 5, "master": 8, "phd": 12}[parental_education]
            
            final_grade = (
                previous_grade * 0.4 +
                study_hours * 2.5 +
                attendance_rate * 15 +
                assignments_submitted * 1.2 +
                parental_ed_score +
                np.random.normal(0, 5)  # noise
            )
            
            final_grade = max(0, min(100, final_grade))
            
            # Create pass/fail status
            pass_fail_status = 1 if final_grade >= 60 else 0
            
            data.append({
                'student_id': student_id,
                'institution_id': institution_id,
                'age': round(age, 1),
                'study_hours': round(study_hours, 1),
                'previous_grade': round(previous_grade, 1),
                'attendance_rate': round(attendance_rate, 3),
                'assignments_submitted': assignments_submitted,
                'parental_education': parental_education,
                'final_grade': round(final_grade, 1),
                'pass_fail_status': pass_fail_status
            })
            
        return pd.DataFrame(data)
    
    def generate_all_data(self, students_per_institution=1000):
        """Generate data for all institutions"""
        all_data = []
        
        for inst_id in range(self.n_institutions):
            inst_data = self.generate_student_data(inst_id, students_per_institution)
            all_data.append(inst_data)
            
        return all_data
    
    def save_data(self, data_list, data_dir="data"):
        """Save data to separate files for each institution"""
        os.makedirs(data_dir, exist_ok=True)
        
        # Save individual institution data
        for i, data in enumerate(data_list):
            filepath = os.path.join(data_dir, f"institution_{i}.csv")
            data.to_csv(filepath, index=False)
            print(f"Saved institution {i} data to {filepath}")
            
        # Save combined data for centralized comparison
        combined_data = pd.concat(data_list, ignore_index=True)
        combined_filepath = os.path.join(data_dir, "combined_data.csv")
        combined_data.to_csv(combined_filepath, index=False)
        print(f"Saved combined data to {combined_filepath}")
        
        # Save metadata
        metadata = {
            "n_institutions": self.n_institutions,
            "students_per_institution": len(data_list[0]),
            "total_students": len(combined_data),
            "features": list(data_list[0].columns),
            "institution_profiles": self.institution_profiles
        }
        
        metadata_filepath = os.path.join(data_dir, "metadata.json")
        with open(metadata_filepath, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"Saved metadata to {metadata_filepath}")
        
        return combined_data

def main():
    """Generate and save student performance data"""
    generator = StudentDataGenerator(n_institutions=5, seed=42)
    
    print("Generating student performance data...")
    data_list = generator.generate_all_data(students_per_institution=1000)
    
    print("\nData generation complete!")
    print(f"Generated data for {len(data_list)} institutions")
    for i, data in enumerate(data_list):
        print(f"Institution {i}: {len(data)} students")
        print(f"  Average final grade: {data['final_grade'].mean():.1f}")
        print(f"  Pass rate: {data['pass_fail_status'].mean():.3f}")
    
    # Save all data
    combined_data = generator.save_data(data_list)
    
    print(f"\nCombined dataset shape: {combined_data.shape}")
    print("\nSample data:")
    print(combined_data.head())
    
    print("\nData generation completed successfully!")

if __name__ == "__main__":
    main()