import subprocess
import sys


def run_dvc_pull(target: str = None) -> bool:
  """Runs 'dvc pull' or pulls a specific target file/folder."""
  cmd = ["dvc", "pull"]
  if target:
    cmd.append(target)

  print(f"Executing: {' '.join(cmd)}")

  try:
    # Run and stream output live to the console
    result = subprocess.run(cmd, check=True, text=True, capture_output=False)
    print("DVC pull completed successfully.")
    return True
  except subprocess.CalledProcessError as e:
    print(f"Error: DVC command failed with exit code {e.returncode}")
    return False
  except FileNotFoundError:
    print("Error: 'dvc' command not found. Is DVC installed in this environment?")
    return False

