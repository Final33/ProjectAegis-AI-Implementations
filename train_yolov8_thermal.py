import os
import torch
import yaml
import argparse
from pathlib import Path
from ultralytics import YOLO

# thermal victim detection training for aegis helmet system
# classes: victim, door, staircase, window, furniture, fire, collapse

CLASSES = ['victim', 'door', 'staircase', 'window', 'furniture', 'fire', 'collapse']
NUM_CLASSES = 7

def create_dataset_yaml(data_dir, output_path):
    # generates the dataset config yaml
    config = {
        'path': str(data_dir),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'nc': NUM_CLASSES,
        'names': CLASSES
    }
    
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"[+] created dataset config: {output_path}")
    return output_path


def apply_thermal_augmentation(img):
    # thermal noise injection and contrast normalization
    import cv2
    import numpy as np
    
    # add gaussian noise to simulate thermal sensor noise
    noise = np.random.normal(0, 5, img.shape).astype(np.int16)
    augmented = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # random contrast adjustment
    alpha = np.random.uniform(0.8, 1.2)
    augmented = np.clip(augmented * alpha, 0, 255).astype(np.uint8)
    
    return augmented


def train_yolov8_thermal(
    data_yaml,
    epochs=150,
    batch_size=32,
    lr=0.001,
    img_size=640,
    model_size='n',
    output_dir='runs/thermal_detect'
):
    # load base model
    model_name = f'yolov8{model_size}.pt'
    model = YOLO(model_name)
    
    print(f"\n{'='*60}")
    print("  YOLOv8 Thermal Victim Detection Training")
    print(f"{'='*60}")
    print(f"  Model: {model_name}")
    print(f"  Classes: {CLASSES}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Learning Rate: {lr}")
    print(f"  Image Size: {img_size}")
    print(f"{'='*60}\n")
    
    # check gpu
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"[+] training device: {device}")
    
    # training config matching essay specs
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=img_size,
        lr0=lr,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.0,
        device=device,
        workers=8,
        project=output_dir,
        name='thermal_v1',
        exist_ok=True,
        pretrained=True,
        optimizer='Adam',
        verbose=True,
        seed=42,
        deterministic=True,
        rect=False,
        cos_lr=True,
        close_mosaic=10,
        resume=False,
        amp=True,
        fraction=1.0,
        profile=False,
        freeze=None,
        multi_scale=False,
        overlap_mask=True,
        mask_ratio=4,
        dropout=0.0,
        val=True,
        plots=True,
        save=True,
        save_period=-1,
        cache=False,
        patience=50,
    )
    
    print(f"\n[+] training complete. model saved to {output_dir}/thermal_v1")
    return results


def export_tensorrt(model_path, output_dir, precision='int8'):
    # export to tensorrt for jetson deployment
    # uses int8 quantization for faster inference (34ms target)
    
    model = YOLO(model_path)
    
    print(f"\n{'='*60}")
    print("  TensorRT Export (INT8 Quantization)")
    print(f"{'='*60}")
    print(f"  Source: {model_path}")
    print(f"  Precision: {precision.upper()}")
    print(f"{'='*60}\n")
    
    # export with tensorrt
    export_path = model.export(
        format='engine',
        device=0,
        simplify=True,
        half=True if precision == 'fp16' else False,
        int8=True if precision == 'int8' else False,
        dynamic=False,
        batch=1,
        workspace=4,
        verbose=True
    )
    
    print(f"[+] tensorrt engine saved: {export_path}")
    return export_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='train yolov8 for thermal victim detection')
    parser.add_argument('--data', type=str, default='thermal_dataset', help='dataset directory')
    parser.add_argument('--epochs', type=int, default=150, help='training epochs')
    parser.add_argument('--batch', type=int, default=32, help='batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--img', type=int, default=640, help='image size')
    parser.add_argument('--model', type=str, default='n', choices=['n', 's', 'm', 'l', 'x'], help='model size')
    parser.add_argument('--export', action='store_true', help='export to tensorrt after training')
    args = parser.parse_args()
    
    # create dataset yaml
    data_yaml = create_dataset_yaml(args.data, 'thermal_data.yaml')
    
    # train
    results = train_yolov8_thermal(
        data_yaml=data_yaml,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        img_size=args.img,
        model_size=args.model
    )
    
    # export if requested
    if args.export:
        best_model = 'runs/thermal_detect/thermal_v1/weights/best.pt'
        if os.path.exists(best_model):
            export_tensorrt(best_model, 'runs/thermal_detect', precision='int8')
        else:
            print("[!] best.pt not found, skipping export")
