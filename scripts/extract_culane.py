"""
CULane Dataset Extraction Script

Extracts and organizes the CULane dataset for LaneLM++ training.
"""

import os
import sys
import argparse
import tarfile
import zipfile
import shutil
from pathlib import Path
import logging

def setup_logging(log_dir):
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, 'extraction.log')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )

    return logging.getLogger(__name__)

def extract_tar_file(tar_path, extract_path, logger):
    """Extract tar.gz file with progress tracking"""
    logger.info(f"Extracting {tar_path}...")

    try:
        with tarfile.open(tar_path, 'r:gz') as tar:
            members = tar.getmembers()
            total_size = sum(m.size for m in members)

            extracted_size = 0
            for member in members:
                tar.extract(member, path=extract_path)
                extracted_size += member.size

                # Log progress every 10%
                if total_size > 0 and extracted_size % (total_size // 10) < member.size:
                    progress = (extracted_size / total_size) * 100
                    logger.info(f"  Progress: {progress:.1f}%")

        logger.info(f"Successfully extracted {tar_path}")
        return True

    except Exception as e:
        logger.error(f"Error extracting {tar_path}: {e}")
        return False

def extract_zip_file(zip_path, extract_path, logger):
    """Extract zip file with progress tracking"""
    logger.info(f"Extracting {zip_path}...")

    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            file_list = zip_ref.infolist()
            total_files = len(file_list)

            for i, file in enumerate(file_list):
                zip_ref.extract(file, extract_path)

                # Log progress every 10%
                if (i + 1) % max(1, total_files // 10) == 0:
                    progress = ((i + 1) / total_files) * 100
                    logger.info(f"  Progress: {progress:.1f}%")

        logger.info(f"Successfully extracted {zip_path}")
        return True

    except Exception as e:
        logger.error(f"Error extracting {zip_path}: {e}")
        return False

def verify_dataset_structure(data_root, logger):
    """Verify that the dataset structure is correct"""
    logger.info("Verifying dataset structure...")

    required_structure = {
        'dirs': ['list', 'laneseg_label_w16'],
        'files': ['list/train.txt', 'list/val.txt', 'list/test.txt']
    }

    missing_items = []

    # Check directories
    for dir_name in required_structure['dirs']:
        dir_path = os.path.join(data_root, dir_name)
        if not os.path.exists(dir_path):
            missing_items.append(f"Directory: {dir_name}")
        elif not os.path.isdir(dir_path):
            missing_items.append(f"Not a directory: {dir_name}")

    # Check files
    for file_name in required_structure['files']:
        file_path = os.path.join(data_root, file_name)
        if not os.path.exists(file_path):
            missing_items.append(f"File: {file_name}")
        elif not os.path.isfile(file_path):
            missing_items.append(f"Not a file: {file_name}")

    # Check for driver directories
    driver_dirs = [d for d in os.listdir(data_root) if d.startswith('driver_')]
    if not driver_dirs:
        missing_items.append("No driver directories found")

    if missing_items:
        logger.warning("Missing or incorrect structure:")
        for item in missing_items:
            logger.warning(f"  - {item}")
        return False
    else:
        logger.info("✓ Dataset structure is correct")
        return True

def count_dataset_samples(data_root, logger):
    """Count samples in each split"""
    logger.info("Counting dataset samples...")

    splits = ['train', 'val', 'test']
    sample_counts = {}

    for split in splits:
        list_file = os.path.join(data_root, 'list', f'{split}.txt')
        if os.path.exists(list_file):
            with open(list_file, 'r') as f:
                count = len([line for line in f.readlines() if line.strip()])
            sample_counts[split] = count
            logger.info(f"  {split}: {count} samples")
        else:
            logger.warning(f"  {split}: List file not found")

    # Check test categories
    test_split_dir = os.path.join(data_root, 'list', 'test_split')
    if os.path.exists(test_split_dir):
        categories = [f for f in os.listdir(test_split_dir) if f.endswith('.txt')]
        logger.info("Test categories:")
        for category in categories:
            cat_file = os.path.join(test_split_dir, category)
            with open(cat_file, 'r') as f:
                count = len([line for line in f.readlines() if line.strip()])
            logger.info(f"  {category}: {count} samples")

    return sample_counts

def check_disk_space(data_root, logger):
    """Check available disk space"""
    logger.info("Checking disk space...")

    try:
        import shutil

        total, used, free = shutil.disk_usage(data_root)

        logger.info(f"  Total space: {total / (1024**3):.1f} GB")
        logger.info(f"  Used space: {used / (1024**3):.1f} GB")
        logger.info(f"  Free space: {free / (1024**3):.1f} GB")

        if free < 50 * 1024**3:  # Less than 50 GB
            logger.warning("Low disk space! Dataset extraction requires ~50 GB free space.")
            return False

        return True

    except Exception as e:
        logger.error(f"Error checking disk space: {e}")
        return False

def create_extraction_report(data_root, output_dir, logger):
    """Create a comprehensive extraction report"""
    logger.info("Creating extraction report...")

    report_file = os.path.join(output_dir, 'extraction_report.txt')

    with open(report_file, 'w') as f:
        f.write("CULane Dataset Extraction Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Extraction Date: {os.popen('date').read().strip()}\n")
        f.write(f"Dataset Root: {data_root}\n\n")

        # Dataset structure
        f.write("Dataset Structure:\n")
        for item in os.listdir(data_root):
            item_path = os.path.join(data_root, item)
            if os.path.isdir(item_path):
                f.write(f"  📁 {item}/\n")
            else:
                size = os.path.getsize(item_path) / (1024**2)  # MB
                f.write(f"  📄 {item} ({size:.1f} MB)\n")

        # Sample counts
        f.write("\nSample Counts:\n")
        splits = ['train', 'val', 'test']
        for split in splits:
            list_file = os.path.join(data_root, 'list', f'{split}.txt')
            if os.path.exists(list_file):
                with open(list_file, 'r') as file:
                    count = len([line for line in file.readlines() if line.strip()])
                f.write(f"  {split}: {count} samples\n")

        # Test categories
        test_split_dir = os.path.join(data_root, 'list', 'test_split')
        if os.path.exists(test_split_dir):
            f.write("\nTest Categories:\n")
            categories = [c for c in os.listdir(test_split_dir) if c.endswith('.txt')]
            for category in categories:
                cat_file = os.path.join(test_split_dir, category)
                with open(cat_file, 'r') as file:
                    count = len([line for line in file.readlines() if line.strip()])
                f.write(f"  {category}: {count} samples\n")

        # Driver directories
        driver_dirs = [d for d in os.listdir(data_root) if d.startswith('driver_')]
        f.write(f"\nDriver Directories: {len(driver_dirs)}\n")
        for driver_dir in sorted(driver_dirs):
            f.write(f"  - {driver_dir}\n")

        # Label files
        label_dir = os.path.join(data_root, 'laneseg_label_w16')
        if os.path.exists(label_dir):
            label_files = [f for f in os.listdir(label_dir) if f.endswith('.png')]
            f.write(f"\nLabel Files: {len(label_files)} PNG files\n")

        # Recommendations
        f.write("\nRecommendations:\n")
        f.write("1. Dataset is ready for LaneLM++ training\n")
        f.write("2. Use config file: configs/culane_config.yaml\n")
        f.write("3. Start with quick_start.py --mode test\n")
        f.write("4. Run: python scripts/train.py --dataset CULane\n")

    logger.info(f"Extraction report saved to {report_file}")

def main():
    parser = argparse.ArgumentParser(description='Extract CULane Dataset for LaneLM++')
    parser.add_argument('--data_root', type=str, default='./CULane',
                       help='CULane dataset root directory')
    parser.add_argument('--extract_all', action='store_true',
                       help='Extract all compressed files')
    parser.add_argument('--verify_only', action='store_true',
                       help='Only verify existing structure, do not extract')
    parser.add_argument('--output_dir', type=str, default='./extraction_logs',
                       help='Directory for extraction logs')

    args = parser.parse_args()

    # Setup logging
    logger = setup_logging(args.output_dir)

    logger.info("CULane Dataset Extraction for LaneLM++")
    logger.info("=" * 50)

    # Check disk space
    if not args.verify_only and not check_disk_space(args.data_root, logger):
        logger.error("Insufficient disk space")
        return 1

    # Files to extract
    extraction_files = []

    if args.extract_all:
        # Always extract list files
        extraction_files.append(('list.tar.gz', True))

        # Driver files (these contain the actual images)
        driver_files = [
            'driver_100_30frame.tar.gz',
            'driver_161_90frame.tar.gz',
            'driver_182_30frame.tar.gz',
            'driver_193_90frame.tar.gz',
            'driver_23_30frame.tar.gz',
            'driver_37_30frame.tar.gz'
        ]
        extraction_files.extend([(f, True) for f in driver_files])

        # Label files
        extraction_files.extend([
            ('laneseg_label_w16.tar.gz', True),
            ('laneseg_label_w16_test.zip', True)
        ])

    # Extract files if requested
    if extraction_files and not args.verify_only:
        logger.info("Starting extraction...")

        for filename, required in extraction_files:
            file_path = os.path.join(args.data_root, filename)

            if os.path.exists(file_path):
                if filename.endswith('.tar.gz'):
                    success = extract_tar_file(file_path, args.data_root, logger)
                elif filename.endswith('.zip'):
                    success = extract_zip_file(file_path, args.data_root, logger)
                else:
                    logger.warning(f"Unknown file type: {filename}")
                    success = False

                if not success and required:
                    logger.error(f"Failed to extract required file: {filename}")
                    return 1
            else:
                if required:
                    logger.error(f"Required file not found: {filename}")
                    return 1
                else:
                    logger.warning(f"Optional file not found: {filename}")

    # Verify structure
    logger.info("Verifying dataset structure...")
    structure_ok = verify_dataset_structure(args.data_root, logger)

    # Count samples
    if structure_ok:
        sample_counts = count_dataset_samples(args.data_root, logger)

    # Create report
    if structure_ok:
        create_extraction_report(args.data_root, args.output_dir, logger)

    # Summary
    logger.info("=" * 50)
    if structure_ok:
        logger.info("✓ CULane dataset extraction completed successfully!")
        logger.info("\nNext steps:")
        logger.info("1. Run: python scripts/quick_start.py --mode test")
        logger.info("2. Configure training in configs/culane_config.yaml")
        logger.info("3. Start training: python scripts/train.py --dataset CULane")
        return 0
    else:
        logger.error("✗ Dataset structure verification failed")
        logger.error("Please check the error messages above and ensure all files are properly extracted")
        return 1

if __name__ == '__main__':
    exit(main())