"""
Check if all required packages are installed
"""

import sys

required_packages = {
    'cv2': 'opencv-python',
    'numpy': 'numpy',
    'pandas': 'pandas',
    'xgboost': 'xgboost',
    'sklearn': 'scikit-learn',
    'tqdm': 'tqdm',
    'tkinter': 'tkinter (built-in)'
}

missing_packages = []
installed_packages = []

print("=" * 60)
print("Checking Required Packages")
print("=" * 60)
print()

for module_name, package_name in required_packages.items():
    try:
        if module_name == 'cv2':
            import cv2
            print(f"[OK] {package_name:20s} - Version: {cv2.__version__}")
        elif module_name == 'numpy':
            import numpy
            print(f"[OK] {package_name:20s} - Version: {numpy.__version__}")
        elif module_name == 'pandas':
            import pandas
            print(f"[OK] {package_name:20s} - Version: {pandas.__version__}")
        elif module_name == 'xgboost':
            import xgboost
            print(f"[OK] {package_name:20s} - Version: {xgboost.__version__}")
        elif module_name == 'sklearn':
            import sklearn
            print(f"[OK] {package_name:20s} - Version: {sklearn.__version__}")
        elif module_name == 'tqdm':
            import tqdm
            print(f"[OK] {package_name:20s} - Version: {tqdm.__version__}")
        elif module_name == 'tkinter':
            import tkinter
            print(f"[OK] {package_name:20s} - Installed (built-in)")
        
        installed_packages.append(package_name)
    except ImportError:
        print(f"[MISSING] {package_name:20s} - NOT INSTALLED")
        missing_packages.append(package_name)

print()
print("=" * 60)
if missing_packages:
    print(f"[ERROR] Missing {len(missing_packages)} package(s):")
    for pkg in missing_packages:
        print(f"   - {pkg}")
    print()
    print("Install missing packages with:")
    print(f"   pip install {' '.join(missing_packages)}")
    print()
    print("Or install all requirements:")
    print("   pip install -r requirements.txt")
else:
    print("[SUCCESS] All required packages are installed!")
    print()
    print("You're ready to run the system:")
    print("   python main.py")
print("=" * 60)

