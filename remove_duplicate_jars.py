import os
import re

def remove_duplicate_jars(directory):
    pattern = re.compile(r"(.*) \d+\.jar$")
    
    files = [f for f in os.listdir(directory) if f.endswith(".jar")]
    original_files = set()
    
    for file in files:
        match = pattern.match(file)
        if match:
            base_name = match.group(1) + ".jar"
            if base_name in files:
                duplicate_path = os.path.join(directory, file)
                print(f"Removing duplicate: {file}")
                os.remove(duplicate_path)
        else:
            original_files.add(file)

if __name__ == "__main__":
    folder_path = input("Enter the folder path: ")
    if os.path.exists(folder_path):
        remove_duplicate_jars(folder_path)
    else:
        print("Invalid directory.")
