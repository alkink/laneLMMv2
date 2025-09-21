"""
Setup Script for LaneLM++ Datasets

Script to extract and organize CULane dataset for LaneLM++ training.
"""

import os
import sys
import argparse
import tarfile
import zipfile
import shutil
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description='Setup CULane dataset for LaneLM++')
    parser.add_argument('--data_root', type=str, default='./CULane',
                       help='Root directory of CULane dataset')
    parser.add_argument('--extract_all', action='store_true',
                       help='Extract all compressed files')
    parser.add_argument('--verify', action='store_true',
                       help='Verify dataset structure')
    return parser.parse_args()

def extract_tar_file(tar_path, extract_path):
    """Extract tar.gz file"""
    print(f"Extracting {tar_path}...")
    try:
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(path=extract_path)
        print(f"Successfully extracted {tar_path}")
        return True
    except Exception as e:
        print(f"Error extracting {tar_path}: {e}")
        return False

def extract_zip_file(zip_path, extract_path):
    """Extract zip file"""
    print(f"Extracting {zip_path}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        print(f"Successfully extracted {zip_path}")
        return True
    except Exception as e:
        print(f"Error extracting {zip_path}: {e}")
        return False

def setup_culane_dataset(data_root, extract_all=False):
    """Setup CULane dataset structure"""
    print(f"Setting up CULane dataset at {data_root}")

    # Create necessary directories
    os.makedirs(data_root, exist_ok=True)

    # Files to extract
    files_to_extract = []

    # Always extract list files
    files_to_extract.append(('list.tar.gz', True))

    # Extract driver files if requested
    if extract_all:
        driver_files = [
            'driver_100_30frame.tar.gz',
            'driver_161_90frame.tar.gz',
            'driver_182_30frame.tar.gz',
            'driver_193_90frame.tar.gz',
            'driver_23_30frame.tar.gz',
            'driver_37_30frame.tar.gz'
        ]
        files_to_extract.extend([(f, True) for f in driver_files])

        # Extract label files
        files_to_extract.extend([
            ('laneseg_label_w16.tar.gz', True),
            ('laneseg_label_w16_test.zip', True)
        ])

    # Extract files
    for filename, required in files_to_extract:
        file_path = os.path.join(data_root, filename)
        if os.path.exists(file_path):
            if filename.endswith('.tar.gz'):
                success = extract_tar_file(file_path, data_root)
            elif filename.endswith('.zip'):
                success = extract_zip_file(file_path, data_root)
            else:
                print(f"Unknown file type: {filename}")
                success = False

            if not success and required:
                print(f"Warning: Failed to extract required file {filename}")
        else:
            if required:
                print(f"Warning: Required file {filename} not found")
            else:
                print(f"Optional file {filename} not found")

def verify_dataset_structure(data_root):
    """Verify that the dataset structure is correct"""
    print(f"\nVerifying dataset structure at {data_root}")

    required_dirs = [
        'list',
        'laneseg_label_w16'
    ]

    required_files = [
        'list/train.txt',
        'list/val.txt',
        'list/test.txt'
    ]

    print("\nChecking directories:")
    for dir_name in required_dirs:
        dir_path = os.path.join(data_root, dir_name)
        if os.path.exists(dir_path) and os.path.isdir(dir_path):
            print(f"  ✓ {dir_name}")
        else:
            print(f"  ✗ {dir_name} - Missing or not a directory")

    print("\nChecking files:")
    for file_name in required_files:
        file_path = os.path.join(data_root, file_name)
        if os.path.exists(file_path) and os.path.isfile(file_path):
            print(f"  ✓ {file_name}")
        else:
            print(f"  ✗ {file_name} - Missing or not a file")

    # Check for image data
    print("\nChecking for image data:")
    image_dirs = []
    for item in os.listdir(data_root):
        item_path = os.path.join(data_root, item)
        if os.path.isdir(item_path) and item.startswith('driver_'):
            image_dirs.append(item)

    if image_dirs:
        for img_dir in image_dirs:
            print(f"  ✓ {img_dir}")
    else:
        print("  ✗ No driver directories found")

    # Check for label data
    label_path = os.path.join(data_root, 'laneseg_label_w16')
    if os.path.exists(label_path):
        label_count = len([f for f in os.listdir(label_path) if f.endswith('.png')])
        print(f"  ✓ Found {label_count} label files")
    else:
        print("  ✗ Label directory not found")

def create_dataset_stats(data_root):
    """Create statistics about the dataset"""
    print("\nCreating dataset statistics...")

    stats = {}

    # Count training samples
    train_file = os.path.join(data_root, 'list', 'train.txt')
    if os.path.exists(train_file):
        with open(train_file, 'r') as f:
            train_lines = len(f.readlines())
        stats['train_samples'] = train_lines
        print(f"Training samples: {train_lines}")

    # Count validation samples
    val_file = os.path.join(data_root, 'list', 'val.txt')
    if os.path.exists(val_file):
        with open(val_file, 'r') as f:
            val_lines = len(f.readlines())
        stats['val_samples'] = val_lines
        print(f"Validation samples: {val_lines}")

    # Count test samples
    test_file = os.path.join(data_root, 'list', 'test.txt')
    if os.path.exists(test_file):
        with open(test_file, 'r') as f:
            test_lines = len(f.readlines())
        stats['test_samples'] = test_lines
        print(f"Test samples: {test_lines}")

    # Check test categories
    test_split_dir = os.path.join(data_root, 'list', 'test_split')
    if os.path.exists(test_split_dir):
        categories = [f for f in os.listdir(test_split_dir) if f.endswith('.txt')]
        stats['test_categories'] = categories
        print(f"Test categories: {len(categories)}")
        for cat in categories:
            cat_file = os.path.join(test_split_dir, cat)
            with open(cat_file, 'r') as f:
                cat_lines = len(f.readlines())
            print(f"  {cat}: {cat_lines} samples")

    return stats

def create_config_template(data_root):
    """Create a configuration template for the dataset"""
    print("\nCreating configuration template...")

    config_template = f"""# CULane Configuration Template
# Update paths as needed

# Data paths
data_root: "{data_root}"
dataset_name: "CULane"

# Dataset statistics (from verification)
num_training_images: {stats.get('train_samples', 'N/A')}
num_validation_images: {stats.get('val_samples', 'N/A')}
num_test_images: {stats.get('test_samples', 'N/A')}

# Model configuration
model:
  encoder_name: "dla34"
  decoder_layers: 6
  decoder_dim: 256
  nbins: 800
  max_length: 40

# Training configuration
batch_size: 16
learning_rate: 1e-4
epochs: 100

# Paths (verify these are correct)
list_dir: "{os.path.join(data_root, 'list')}"
image_dir: "{data_root}"
label_dir: "{os.path.join(data_root, 'laneseg_label_w16')}"
"""

    config_path = os.path.join(data_root, 'config_template.yaml')
    with open(config_path, 'w') as f:
        f.write(config_template)

    print(f"Configuration template saved to: {config_path}")

def main():
    args = parse_args()

    if not os.path.exists(args.data_root):
        print(f"Error: Data root {args.data_root} does not exist")
        return

    print("LaneLM++ Dataset Setup Tool")
    print("=" * 50)

    # Setup dataset
    if args.extract_all:
        setup_culane_dataset(args.data_root, extract_all=True)

    # Verify structure
    if args.verify:
        verify_dataset_structure(args.data_root)

    # Create statistics
    stats = create_dataset_stats(args.data_root)

    # Create configuration template
    if stats:
        create_config_template(args.data_root)

    print("\nSetup complete!")
    print("\nNext steps:")
    print("1. Verify all required files are present")
    print("2. Update the configuration template with correct paths")
    print("3. Start training with: python scripts/train.py --config configs/culane_config.yaml")

if __name__ == '__main__':
    main()