import os
import torch
import argparse
import numpy as np
from PIL import Image
from pi3.utils.basic import load_images_as_tensor, write_ply
from pi3.utils.geometry import depth_edge
from pi3.utils.checkpoint import DEFAULT_CHECKPOINT, load_model

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run Wat3r inference on underwater images or video.")

    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to an image directory or a video file.")
    parser.add_argument("--output_dir", type=str, default='output',
                        help="Directory to save results (point cloud, clean images, water params).")
    parser.add_argument("--interval", type=int, default=-1,
                        help="Frame sampling interval. Default: 1 for image dir, 10 for video.")
    parser.add_argument("--num_images", type=int, default=None,
                        help="Max number of frames to load. Default: all.")
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CHECKPOINT),
                        help="Path to model checkpoint (.bin, .safetensors or .pth).")
    parser.add_argument("--device", type=str, default='cuda',
                        help="Device to run on ('cuda' or 'cpu').")

    args = parser.parse_args()
    if args.interval < 0:
        args.interval = 10 if args.data_path.lower().endswith(('.mp4', '.mov', '.avi')) else 1
    print(f'Sampling interval: {args.interval}')

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device)

    print("Loading model...")
    model = load_model(args.ckpt, device)
    print(f"Loaded checkpoint: {args.ckpt}")

    imgs = load_images_as_tensor(
        args.data_path, interval=args.interval, num_images=args.num_images
    ).to(device)
    print(f"Loaded {imgs.shape[0]} frames, shape: {imgs.shape}")

    print("Running inference...")
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=dtype, enabled=device.type == 'cuda'):
            res = model(imgs[None])


    masks = ~depth_edge(res['local_points'][..., 2], rtol=0.03)
    masks = masks[0].cpu()


    clean_for_color = res['clean_image'][0].permute(0, 2, 3, 1).cpu().float().clamp(0, 1)
    ply_path = os.path.join(args.output_dir, 'pointcloud.ply')
    write_ply(res['points'][0][masks].cpu(), clean_for_color[masks], ply_path)
    print(f"Saved point cloud -> {ply_path}")


    clean_imgs = res['clean_image'][0].cpu().float().clamp(0, 1)
    for i, img in enumerate(clean_imgs):
        out = (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        Image.fromarray(out).save(os.path.join(args.output_dir, f'clean_{i:04d}.png'))
    print(f"Saved {len(clean_imgs)} clean images -> {args.output_dir}/clean_*.png")


    water_params = res['water_params'][0].cpu().float().numpy()
    water_path = os.path.join(args.output_dir, 'water_params.txt')
    np.savetxt(water_path, water_params, header='water optical params (N x 9)', fmt='%.6f')
    print(f"Saved water params -> {water_path}")


    poses = res['camera_poses'][0].cpu().float().numpy()
    print(f"\nCamera poses (N={len(poses)}):")
    for i, pose in enumerate(poses):
        print(f"  Frame {i:03d}: t = {pose[:3, 3].round(4)}")

    print("\nDone.")
