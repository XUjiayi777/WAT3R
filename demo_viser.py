"""
Wat3r 3D Point-Cloud Video Visualization with viser.
Usage:
    python demo_viser.py --input /path/to/video.mp4
    python demo_viser.py --input /path/to/image_folder
    python demo_viser.py --input /path/to/video.mp4 --num_images 30 --interval 5
"""

import os
import sys
import time
import argparse
from typing import List

import numpy as np
import torch

import viser
import viser.transforms as viser_tf
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pi3.utils.checkpoint import DEFAULT_CHECKPOINT, load_model
from pi3.utils.basic import load_images_as_tensor, write_ply


def run_inference(
    image_path: str,
    checkpoint: str = None,
    device: str = "cuda",
    num_images: int = None,
    interval: int = 1,
) -> dict:
    print(f"Using device: {device}")

    model = load_model(checkpoint, device)

    print(f"Loading images from {image_path} ...")
    imgs = load_images_as_tensor(image_path, num_images=num_images, interval=interval).to(device)
    print(f"Loaded {imgs.shape[0]} images  shape={imgs.shape}")

    dtype = (torch.bfloat16
             if torch.cuda.is_available()
             and torch.cuda.get_device_capability()[0] >= 8
             else torch.float16)

    print("Running inference ...")
    with torch.no_grad():
        with torch.amp.autocast('cuda', dtype=dtype, enabled=device.startswith('cuda')):
            pred = model(imgs[None])

    result = {
        "images":       imgs.cpu().float().numpy(),
        "clean_images": pred["clean_image"][0].detach().float().cpu().numpy(),
        "points":       pred["points"][0].detach().float().cpu().numpy(),
        "local_points": pred["local_points"][0].detach().float().cpu().numpy(),
        "camera_c2w":   pred["camera_poses"][0].detach().float().cpu().numpy(),
    }

    del model
    torch.cuda.empty_cache()
    return result


def viser_wrapper(
    pred_dict: dict,
    port: int = 8080,
    init_depth_keep_pct: float = 90.0,
    point_source: str = "world",
    fps: float = 5.0,
):
    print(f"Starting viser server on port {port} ...")
    server = viser.ViserServer(host="0.0.0.0", port=port)
    server.gui.configure_theme(titlebar_content=None, control_layout="collapsible")

    images = pred_dict["images"]
    clean_images = pred_dict["clean_images"]
    camera_c2w = pred_dict["camera_c2w"]

    if point_source == "local":
        world_points = pred_dict["local_points"]
    else:
        world_points = pred_dict["points"]

    S, _, H_img, W_img = images.shape
    _, H_pt, W_pt, _ = world_points.shape

    points_per_frame = world_points.reshape(S, -1, 3)
    depth_per_frame = pred_dict["local_points"][..., 2].reshape(S, -1)

    def _to_uint8(arr_nchw):
        return (arr_nchw.transpose(0, 2, 3, 1).clip(0, 1) * 255).astype(np.uint8)

    def _resize(arr, th, tw):
        if arr.shape[1] == th and arr.shape[2] == tw:
            return arr
        out = np.zeros((arr.shape[0], th, tw, 3), dtype=arr.dtype)
        for s in range(arr.shape[0]):
            out[s] = cv2.resize(arr[s], (tw, th), interpolation=cv2.INTER_LINEAR)
        return out

    colors_original = _resize(_to_uint8(images), H_pt, W_pt).reshape(S, -1, 3)
    colors_clean = _resize(_to_uint8(clean_images), H_pt, W_pt).reshape(S, -1, 3)
    colors_per_frame = [colors_clean, colors_original]

    all_pts = points_per_frame.reshape(-1, 3)
    valid = np.isfinite(all_pts).all(axis=1)
    scene_center = np.mean(all_pts[valid], axis=0) if valid.any() else np.zeros(3)

    points_per_frame = points_per_frame - scene_center
    cam_to_world = camera_c2w.copy()
    cam_to_world[:, :3, 3] -= scene_center

    filtered_pts: List[np.ndarray] = []
    filtered_masks: List[np.ndarray] = []
    for f in range(S):
        pts = points_per_frame[f]
        df = depth_per_frame[f]
        pos_finite = np.isfinite(df) & (df > 0)
        mask = np.isfinite(pts).all(axis=1) & pos_finite
        pos_depths = df[pos_finite]
        if pos_depths.size > 0:
            max_depth = np.percentile(pos_depths, init_depth_keep_pct)
            mask &= (df <= max_depth)
        filtered_pts.append(pts[mask])
        filtered_masks.append(mask)

    def _get_filtered_cols(f: int) -> np.ndarray:
        idx = 0 if gui_use_clean.value else 1
        return colors_per_frame[idx][f][filtered_masks[f]]

    fy = 1.1 * H_img
    fov = float(2 * np.arctan2(H_img / 2, fy))
    aspect = W_img / H_img

    gui_frame = server.gui.add_slider(
        "Frame", min=0, max=S - 1, step=1, initial_value=0,
    )
    gui_play = server.gui.add_checkbox("Play", initial_value=False)
    gui_fps = server.gui.add_slider(
        "FPS", min=1, max=30, step=1, initial_value=int(fps),
    )
    gui_follow_cam = server.gui.add_checkbox("Follow Camera", initial_value=False)
    gui_depth_pct = server.gui.add_slider(
        "Keep Closest % (depth)", min=1, max=100, step=0.5,
        initial_value=init_depth_keep_pct,
    )
    gui_point_size = server.gui.add_slider(
        "Point Size", min=0.0001, max=0.01, step=0.0001, initial_value=0.001,
    )
    gui_use_clean = server.gui.add_checkbox("Use Clean Image Colors", initial_value=True)
    gui_show_frustums = server.gui.add_checkbox("Show Frustums", initial_value=True)
    gui_show_trail = server.gui.add_checkbox("Show Camera Trail", initial_value=True)
    gui_ply_path = server.gui.add_text("PLY Save Path", initial_value="output.ply")
    gui_save_ply = server.gui.add_button("Save PLY")

    pcd_handles: List[viser.PointCloudHandle | None] = [None] * S
    frame_handles: List[viser.FrameHandle | None] = [None] * S
    frustum_handles: List[viser.CameraFrustumHandle | None] = [None] * S
    trail_handle = [None]

    built_up_to = [-1]

    def ensure_frame_built(f: int):
        """Create scene objects for frame f if not yet created."""
        if frame_handles[f] is not None:
            return

        c2w = cam_to_world[f]
        T = viser_tf.SE3.from_matrix(c2w[:3, :])

        frame_handles[f] = server.scene.add_frame(
            f"frame_{f}",
            wxyz=T.rotation().wxyz,
            position=T.translation(),
            axes_length=0.05, axes_radius=0.002, origin_radius=0.002,
        )

        img_uint8 = (images[f].transpose(1, 2, 0).clip(0, 1) * 255).astype(np.uint8)
        frustum_handles[f] = server.scene.add_camera_frustum(
            f"frame_{f}/frustum",
            fov=fov, aspect=aspect, scale=0.05,
            image=img_uint8,
            line_width=1.0,
        )
        T = viser_tf.SE3.from_matrix(cam_to_world[f][:3, :])

        @frustum_handles[f].on_click
        def _(event: viser.GuiEvent):
            client = event.client
            if client is not None:
                client.camera.wxyz = T.rotation().wxyz
                client.camera.position = T.translation()

                gui_follow_cam.value = False

        pts = filtered_pts[f]
        cols = _get_filtered_cols(f)
        if pts.shape[0] > 0:
            pcd_handles[f] = server.scene.add_point_cloud(
                name=f"pcd_{f}",
                points=pts,
                colors=cols,
                point_size=gui_point_size.value,
                point_shape="circle",
            )

    def rebuild_filtered(keep_pct: float):
        """Recompute depth-filtered points for all frames."""
        for f in range(S):
            pts = points_per_frame[f]
            df = depth_per_frame[f]
            pos_finite = np.isfinite(df) & (df > 0)
            mask = np.isfinite(pts).all(axis=1) & pos_finite
            pos_depths = df[pos_finite]
            if pos_depths.size > 0:
                max_depth = np.percentile(pos_depths, keep_pct)
                mask &= (df <= max_depth)
            filtered_pts[f] = pts[mask]
            filtered_masks[f] = mask

    def update_trail(frame_idx: int):
        if trail_handle[0] is not None:
            trail_handle[0].remove()
            trail_handle[0] = None

        if not gui_show_trail.value or frame_idx < 1:
            return

        positions = np.array([cam_to_world[i][:3, 3] for i in range(frame_idx + 1)])
        trail_handle[0] = server.scene.add_spline_catmull_rom(
            "camera_trail",
            positions=positions,
            color=(255, 100, 100),
            line_width=2.0,
        )

    def update_scene(frame_idx: int):
        """Show frames 0..frame_idx, hide frames frame_idx+1..S-1."""
        for f in range(built_up_to[0] + 1, frame_idx + 1):
            ensure_frame_built(f)
        built_up_to[0] = max(built_up_to[0], frame_idx)

        for f in range(built_up_to[0] + 1):
            vis = (f <= frame_idx)
            show_cam = vis and gui_show_frustums.value and not gui_follow_cam.value
            if frame_handles[f] is not None:
                frame_handles[f].visible = show_cam
            if frustum_handles[f] is not None:
                frustum_handles[f].visible = show_cam
            if pcd_handles[f] is not None:
                pcd_handles[f].visible = vis

        update_trail(frame_idx)

        if gui_follow_cam.value:
            c2w = cam_to_world[frame_idx]
            T = viser_tf.SE3.from_matrix(c2w[:3, :])
            for client in server.get_clients().values():
                client.camera.wxyz = T.rotation().wxyz
                client.camera.position = T.translation()

    @gui_frame.on_update
    def _(_):
        update_scene(int(gui_frame.value))

    @gui_depth_pct.on_update
    def _(_):
        keep_pct = gui_depth_pct.value
        rebuild_filtered(keep_pct)
        for f in range(built_up_to[0] + 1):
            if pcd_handles[f] is not None:
                pcd_handles[f].remove()
                pcd_handles[f] = None
            pts = filtered_pts[f]
            cols = _get_filtered_cols(f)
            if pts.shape[0] > 0:
                pcd_handles[f] = server.scene.add_point_cloud(
                    name=f"pcd_{f}",
                    points=pts,
                    colors=cols,
                    point_size=gui_point_size.value,
                    point_shape="circle",
                )
                pcd_handles[f].visible = (f <= int(gui_frame.value))

    @gui_point_size.on_update
    def _(_):
        for f in range(built_up_to[0] + 1):
            if pcd_handles[f] is not None:
                pcd_handles[f].point_size = gui_point_size.value

    @gui_show_frustums.on_update
    def _(_):
        vis = gui_show_frustums.value
        cur = int(gui_frame.value)
        for f in range(built_up_to[0] + 1):
            show = vis and (f <= cur)
            if frame_handles[f] is not None:
                frame_handles[f].visible = show
            if frustum_handles[f] is not None:
                frustum_handles[f].visible = show

    @gui_use_clean.on_update
    def _(_):
        for f in range(built_up_to[0] + 1):
            if pcd_handles[f] is not None:
                pcd_handles[f].remove()
                pcd_handles[f] = None
            pts = filtered_pts[f]
            cols = _get_filtered_cols(f)
            if pts.shape[0] > 0:
                pcd_handles[f] = server.scene.add_point_cloud(
                    name=f"pcd_{f}",
                    points=pts,
                    colors=cols,
                    point_size=gui_point_size.value,
                    point_shape="circle",
                )
                pcd_handles[f].visible = (f <= int(gui_frame.value))

    @gui_follow_cam.on_update
    def _(_):
        cur = int(gui_frame.value)
        if gui_follow_cam.value:
            for f in range(built_up_to[0] + 1):
                if frame_handles[f] is not None:
                    frame_handles[f].visible = False
                if frustum_handles[f] is not None:
                    frustum_handles[f].visible = False
            c2w = cam_to_world[cur]
            T = viser_tf.SE3.from_matrix(c2w[:3, :])
            for client in server.get_clients().values():
                client.camera.wxyz = T.rotation().wxyz
                client.camera.position = T.translation()
        else:
            vis = gui_show_frustums.value
            for f in range(built_up_to[0] + 1):
                show = vis and (f <= cur)
                if frame_handles[f] is not None:
                    frame_handles[f].visible = show
                if frustum_handles[f] is not None:
                    frustum_handles[f].visible = show

    @gui_show_trail.on_update
    def _(_):
        update_trail(int(gui_frame.value))

    @gui_save_ply.on_click
    def _(_):
        cur = int(gui_frame.value)
        pts_list, cols_list = [], []
        for f in range(cur + 1):
            pts = filtered_pts[f]
            cols = _get_filtered_cols(f)
            if pts.shape[0] > 0:
                pts_list.append(pts)
                cols_list.append(cols)
        if not pts_list:
            print("No points to save.")
            return
        all_pts = np.concatenate(pts_list, axis=0)
        all_cols = np.concatenate(cols_list, axis=0)
        ply_path = gui_ply_path.value.strip() or "output.ply"
        write_ply(all_pts, all_cols.astype(np.float32) / 255.0, ply_path)
        print(f"Saved {all_pts.shape[0]} points to {os.path.abspath(ply_path)}")

    update_scene(0)

    first_c2w = cam_to_world[0]
    T_first = viser_tf.SE3.from_matrix(first_c2w[:3, :])

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.wxyz = T_first.rotation().wxyz
        client.camera.position = T_first.translation()
        client.camera.up_direction = (0.0, -1.0, 0.0)

    print(f"Viser server running at http://0.0.0.0:{port}")

    while True:
        if gui_play.value:
            cur = int(gui_frame.value)
            nxt = cur + 1
            if nxt >= S:
                nxt = 0
            gui_frame.value = nxt
            time.sleep(1.0 / gui_fps.value)
        else:
            time.sleep(0.05)


def parse_args():
    p = argparse.ArgumentParser(description="Wat3r video point-cloud viewer (viser)")
    p.add_argument("--input", type=str, required=True,
                   help="Path to a video (.mp4) or image folder")
    p.add_argument("--checkpoint", type=str, default=str(DEFAULT_CHECKPOINT))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--num_images", type=int, default=80,
                   help="Max frames to load (default: all)")
    p.add_argument("--interval", type=int, default=15)
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--depth_keep_pct", type=float, default=100.0)
    p.add_argument("--point_source", type=str, default="world",
                   choices=["world", "local"])
    p.add_argument("--fps", type=float, default=1)
    return p.parse_args()


def main():
    args = parse_args()
    pred_dict = run_inference(
        image_path=args.input,
        checkpoint=args.checkpoint,
        device=args.device,
        num_images=args.num_images,
        interval=args.interval,
    )
    viser_wrapper(
        pred_dict,
        port=args.port,
        init_depth_keep_pct=args.depth_keep_pct,
        point_source=args.point_source,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
