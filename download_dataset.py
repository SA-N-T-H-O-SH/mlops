import os
import shutil
from pathlib import Path

def download():
    print("=" * 60)
    print("Roboflow Dataset Downloader")
    print("=" * 60)
    print("To download the dataset, you need a Roboflow API key.")
    print("If you don't have one, sign up for free at https://roboflow.com")
    print("Retrieve your key from: https://app.roboflow.com/customize/api")
    print("-" * 60)
    
    # Try getting API key from environment variable or dotenv
    api_key = os.getenv("ROBOFLOW_API_KEY")
    
    if not api_key:
        # Check if python-dotenv is available to read from .env file
        try:
            from dotenv import load_dotenv
            load_dotenv()
            api_key = os.getenv("ROBOFLOW_API_KEY")
        except ImportError:
            pass
            
    if not api_key:
        api_key = input("Enter your Roboflow API Key: ").strip()
    
    if not api_key:
        print("❌ Error: API key is required to download the dataset.")
        return

    # Check if roboflow python package is installed, if not try installing it
    try:
        import roboflow
    except ImportError:
        print("Installing the 'roboflow' package...")
        import subprocess
        import sys
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "roboflow"])
            import roboflow
        except Exception as install_err:
            print(f"❌ Failed to automatically install 'roboflow' package: {install_err}")
            print("Please run: pip install roboflow")
            return

    try:
        # Initialize Roboflow client
        rf = roboflow.Roboflow(api_key=api_key)
        
        # Project configuration from data.yaml
        workspace_id = "coursework-uicez"
        project_id = "forest-animals-ykhhj"
        version_num = 1
        
        print(f"\nDownloading version {version_num} of project '{project_id}' from workspace '{workspace_id}'...")
        project = rf.workspace(workspace_id).project(project_id)
        
        # Download dataset into a temporary folder
        dataset = project.version(version_num).download(model_format="yolov8", location="./temp_dataset")
        
        # Paths to move files to correct locations relative to data/data.yaml
        temp_dir = Path("./temp_dataset")
        dest_dir = Path(".")
        
        folders_to_move = ["train", "valid", "test"]
        for folder in folders_to_move:
            src_folder = temp_dir / folder
            dst_folder = dest_dir / folder
            
            if src_folder.exists():
                if dst_folder.exists():
                    print(f"Removing existing '{folder}' directory...")
                    shutil.rmtree(dst_folder)
                
                print(f"Moving '{folder}' to project root...")
                shutil.move(str(src_folder), str(dst_folder))
        
        # Clean up temp folder
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
            
        print("\n✅ Dataset downloaded and structured successfully!")
        print("Folders 'train', 'valid', and 'test' are now in your workspace root directory.")
        print("You can run 'python train.py' to train your model.")
        
    except Exception as e:
        print(f"\n❌ An error occurred during download: {e}")

if __name__ == "__main__":
    download()
