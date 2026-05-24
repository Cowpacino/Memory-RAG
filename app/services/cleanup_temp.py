import os

def cleanup_temporary_file(filepath: str):
    """Utility function to delete the file."""
    if os.path.exists(filepath):
        try:
            os.remove(filepath)
            print(f"Cleaned up video file: {filepath}")
        except PermissionError:
            print(f"Warning: Could not delete {filepath} right now.")


    
        



