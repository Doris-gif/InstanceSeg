import warnings
import yaml
import os
from tempfile import NamedTemporaryFile
from ultralytics import YOLO
import argparse

# Ignore irrelevant warnings
warnings.filterwarnings('ignore')


def load_config(config_path):
    """Load and parse configuration file"""
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        try:
            return yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"Configuration file parsing error: {e}")


def validate_config(config):
    """Validate the integrity and correctness of the configuration file"""
    # Validate required configuration sections
    required_sections = ['model', 'dataset', 'training', 'hardware', 'output']
    for section in required_sections:
        if section not in config:
            raise ValueError(f"Configuration file missing required section: {section}")

    # Validate task type
    if config['model']['task'] != 'segment':
        raise ValueError(f"Segmentation task must set task: segment, current value: {config['model']['task']}")

    # Validate model configuration file existence
    model_config_path = config['model']['config_path']
    if not os.path.exists(model_config_path):
        # Try to find in ultralytics default configuration directory
        ultralytics_cfg_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                           'ultralytics', 'cfg', 'models', 'v11')
        possible_paths = [
            model_config_path,
            os.path.join(os.getcwd(), model_config_path),
            os.path.join(ultralytics_cfg_dir, model_config_path)
        ]

        found = False
        for path in possible_paths:
            if os.path.exists(path):
                config['model']['config_path'] = path
                found = True
                break

        if not found:
            raise FileNotFoundError(
                f"Model configuration file not found: {model_config_path}\n"
                f"Tried the following paths:\n" + "\n".join(possible_paths)
            )

    # Validate pre-trained weights (if provided)
    if config['model']['pretrained_weights']:
        # Normalize path format
        config['model']['pretrained_weights'] = os.path.normpath(config['model']['pretrained_weights'])
        if not os.path.exists(config['model']['pretrained_weights']):
            raise FileNotFoundError(
                f"Pre-trained weights file not found: {config['model']['pretrained_weights']}\n"
                f"Please check if the path is correct, or remove this configuration item to download automatically"
            )
        # Check if file size is reasonable (at least 1MB)
        if os.path.getsize(config['model']['pretrained_weights']) < 1024 * 1024:
            warnings.warn(
                f"Pre-trained weights file may be incomplete, size is only {os.path.getsize(config['model']['pretrained_weights'])} bytes")

    # Validate dataset configuration
    dataset = config['dataset']
    required_dataset = ['train_images', 'val_images', 'train_labels', 'val_labels', 'nc', 'names']
    for param in required_dataset:
        if param not in dataset:
            raise ValueError(f"Dataset configuration missing required parameter: {param}")

    # Validate class configuration
    if not isinstance(dataset['names'], list):
        raise TypeError(f"Class names (names) must be in list format, current type: {type(dataset['names'])}")
    if len(dataset['names']) != dataset['nc']:
        raise ValueError(f"Number of classes (nc={dataset['nc']}) does not match class name list length ({len(dataset['names'])})")
    for i, name in enumerate(dataset['names']):
        if not isinstance(name, str):
            raise TypeError(f"Class name at position {i + 1} must be a string, current type: {type(name)}")

    # Validate path validity
    path_mapping = [
        ('Training set images', dataset['train_images']),
        ('Training set labels', dataset['train_labels']),
        ('Validation set images', dataset['val_images']),
        ('Validation set labels', dataset['val_labels'])
    ]
    if 'test_images' in dataset and dataset['test_images']:
        path_mapping.append(('Test set images', dataset['test_images']))
    if 'test_labels' in dataset and dataset['test_labels']:
        path_mapping.append(('Test set labels', dataset['test_labels']))

    for name, path in path_mapping:
        if not os.path.isdir(path):
            raise NotADirectoryError(f"{name} path is not a valid folder: {path}")

    # Validate learning rate parameters
    training = config['training']
    learning_rate_params = ['lr0', 'lrf', 'momentum', 'weight_decay', 'warmup_epochs', 'warmup_bias_lr']
    for param in learning_rate_params:
        if param not in training:
            warnings.warn(f"Training configuration missing learning rate parameter: {param}, default value will be used")

    return True


def create_temp_data_file(dataset_config):
    """Create temporary dataset configuration file required by YOLO"""
    data_content = {
        'train': dataset_config['train_images'],
        'val': dataset_config['val_images'],
        'train_labels': dataset_config['train_labels'],
        'val_labels': dataset_config['val_labels'],
        'nc': dataset_config['nc'],
        'names': dataset_config['names']
    }

    if 'test_images' in dataset_config and dataset_config['test_images']:
        data_content['test'] = dataset_config['test_images']
    if 'test_labels' in dataset_config and dataset_config['test_labels']:
        data_content['test_labels'] = dataset_config['test_labels']

    temp_file = NamedTemporaryFile(mode='w', delete=False, suffix='.yaml', encoding='utf-8')
    yaml.dump(data_content, temp_file, sort_keys=False, allow_unicode=True)
    temp_path = temp_file.name
    temp_file.close()

    return temp_path


def main(config_path='config_segment.yaml'):
    """Main function: load configuration and start training"""
    temp_data_path = None
    try:
        # Load configuration
        print(f"加载配置文件: {config_path}")
        config = load_config(config_path)

        # Validate configuration
        validate_config(config)
        print("Configuration file validation passed")

        # Parse configuration parameters
        model_cfg = config['model']
        dataset_cfg = config['dataset']
        training_cfg = config['training']
        hardware_cfg = config['hardware']
        output_cfg = config['output']

        # Print class information
        print(f"类别 ({dataset_cfg['nc']} 类): {', '.join(dataset_cfg['names'])}")

        # Print learning rate configuration
        print(f"Learning rate configuration: Initial learning rate={training_cfg.get('lr0', 0.01)}, "
              f"Final learning rate factor={training_cfg.get('lrf', 0.01)}, "
              f"Momentum={training_cfg.get('momentum', 0.937)}")

        # Create temporary dataset configuration file
        temp_data_path = create_temp_data_file(dataset_cfg)
        #print(f"Generated temporary dataset configuration: {temp_data_path}")

        # Initialize model
        print(f"加载模型配置: {model_cfg['config_path']}")
        model = YOLO(model_cfg['config_path'])

        # Load pre-trained weights
        pretrained_loaded = False
        if model_cfg['pretrained_weights']:
            try:
                print(f"加载预训练权重: {model_cfg['pretrained_weights']}")
                # Explicitly load weights
                model.load(model_cfg['pretrained_weights'])
                print("Local pre-trained weights loaded successfully")
                pretrained_loaded = True
            except Exception as e:
                print(f"Failed to load local weights: {str(e)}")
                # Do not download automatically after failure, force user to handle
                raise RuntimeError("Please check if the pre-trained weights file is complete or matches the model")

        # If no local weights are loaded and no user-specified weights, use official weights
        if not pretrained_loaded and not model_cfg['pretrained_weights']:
            print("No local pre-trained weights specified, will use official pre-trained weights")

        # Prepare training parameters, including new learning rate parameters
        train_params = {
            'data': temp_data_path,
            'task': model_cfg['task'],
            'imgsz': training_cfg['imgsz'],
            'epochs': training_cfg['epochs'],
            'batch': training_cfg['batch'],
            'single_cls': training_cfg['single_cls'],
            'close_mosaic': training_cfg['close_mosaic'],
            'optimizer': training_cfg['optimizer'],
            'amp': training_cfg['amp'],
            'cache': training_cfg['cache'],
            'device': hardware_cfg['device'],
            'workers': hardware_cfg['workers'],
            'project': output_cfg['project'],
            'name': output_cfg['name'],
            'resume': output_cfg['resume'],
            # Disable early stopping: set patience=0
            'patience': 0,

            # Learning rate related parameters
            'lr0': training_cfg.get('lr0', 0.01),
            'lrf': training_cfg.get('lrf', 0.01),
            'momentum': training_cfg.get('momentum', 0.937),
            'weight_decay': training_cfg.get('weight_decay', 0.0005),
            'warmup_epochs': training_cfg.get('warmup_epochs', 3.0),
            'warmup_bias_lr': training_cfg.get('warmup_bias_lr', 0.1)
        }

        # Handle training resume
        if output_cfg['resume'] and output_cfg['resume_path']:
            if os.path.exists(output_cfg['resume_path']):
                model = YOLO(output_cfg['resume_path'])
                print(f"Resuming training from checkpoint: {output_cfg['resume_path']}")
            else:
                raise FileNotFoundError(f"Resume weights file not found: {output_cfg['resume_path']}")

        # Start training
        print("Starting image segmentation model training (early stopping mechanism disabled)...")
        results = model.train(** train_params)

        #print(f"Training completed, results saved to: {output_cfg['project']}/{output_cfg['name']}")
        return results

    except Exception as e:
        print(f"Training failed: {str(e)}")
        raise
    finally:
        # Clean up temporary files
        if temp_data_path and os.path.exists(temp_data_path):
            os.remove(temp_data_path)
            #print(f"Cleaned up temporary file: {temp_data_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='YOLO11 Image Segmentation Training Script')
    parser.add_argument('--config', type=str, default='config_segment.yaml', help='Path to configuration file')
    args = parser.parse_args()

    main(args.config)