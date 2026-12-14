import sys
sys.path.append('.')

from datasets.base.base_dataset import BaseDataset
import os
import numpy as np
import os.path as osp
from datasets.base.transforms import *
import glob
import json
import cv2
from datasets.WaterEffect.water_effect import WaterEffectGenerator

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

def imread_cv2(path, options=cv2.IMREAD_COLOR):
    """ Open an image or a depthmap with opencv-python.
    """
    if path.endswith(('.exr', 'EXR')):
        options = cv2.IMREAD_ANYDEPTH
    img = cv2.imread(path, options)
    if img is None:
        raise IOError(f'Could not load image={path} with {options=}')
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def read_pose(pose_path):
    with open(pose_path) as f:
            r_info = json.load(f)

    w2c_raw = np.array(r_info["extrinsic"]).reshape(4, 4)

    fixed_w2c = w2c_raw.copy()
    fixed_w2c[:3, 1] *= -1
    c2w = np.linalg.inv(fixed_w2c)

    K = np.array([[r_info["f_x"], 0, r_info["c_x"]],
                [0, r_info["f_y"], r_info["c_y"]],
                [0, 0, 1]])

    return K, c2w

class MVSSynthDataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        verbose=False,
        max_distance=16,
        seq_num=-1,
        apply_water_effects=False,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.verbose = verbose
        self.dataset_label = 'MVSSynth'
        self.max_distance = max_distance
        self.data_root = data_root

        self.apply_water_effects = apply_water_effects
        self.water_generator = None

        if self.apply_water_effects:
            print("MVSSynth dataset will apply water effects")
            self.water_generator = WaterEffectGenerator()

        json_path = osp.join(self.data_root, 'num_images.json')
        if osp.exists(json_path):
            with open(json_path, 'r') as f:
                counts = json.load(f)

            self.num_imgs = {f"{i:04d}": count for i, count in enumerate(counts)}
            self.sequences = sorted(list(self.num_imgs.keys()))
        else:
            self.sequences = sorted([d for d in os.listdir(self.data_root)
                                if osp.isdir(osp.join(self.data_root, d)) and d.isdigit()])
            self.num_imgs = {}
            for scene in self.sequences:
                img_dir = osp.join(self.data_root, scene, 'images')
                self.num_imgs[scene] = len(glob.glob(osp.join(img_dir, "*.png")))

        if seq_num > 0:
            self.sequences = self.sequences[:seq_num]

        if self.verbose:
            print(f'[{self.dataset_label}] Sequences of {self.dataset_label} dataset:', self.sequences)
        print(f'[{self.dataset_label}] Found {len(self.sequences)} scenes in {data_root}', flush=True)

    def __len__(self):
        return len(self.sequences)

    def _get_views(self, index, resolution, rng):
        scene = self.sequences[index]
        num_imgs = self.num_imgs[scene]

        if self.frame_num > 40 and rng.random() < self.random_sample_thres:
            should_replace = num_imgs < self.frame_num
            idxs = list(rng.choice(num_imgs, size=self.frame_num, replace=should_replace))
        else:
            idxs = [rng.integers(0, num_imgs)]

            max_distance = int(self.max_distance / 8 * self.frame_num)
            start_idx = max(0, idxs[-1] - max_distance)
            end_idx = min(num_imgs-1, start_idx + 2*max_distance)
            start_idx = max(0, end_idx - 2*max_distance)
            valid_indices = np.arange(start_idx, end_idx + 1)

            should_replace = len(valid_indices) < self.frame_num - 1
            idxs.extend(list(rng.choice(valid_indices, self.frame_num-1, replace=should_replace)))

        self.this_views_info = dict(scene=scene, pairs=idxs)

        dry_params = np.zeros(9, dtype=np.float32)
        water_params_np = dry_params
        water_params = None

        if self.water_generator is not None:
            water_params = self.water_generator.generate_water_params(rng)
            water_params_np = np.array([
                        *water_params['attenuation'],
                        *water_params['backscatter'],
                        *water_params['backscatter_color']
                    ], dtype=np.float32)

        views = []
        for idx in idxs:
            fname = f"{idx:04d}"
            impath = osp.join(self.data_root, scene, "images", f"{fname}.png")
            depthpath = osp.join(self.data_root, scene, "depths", f"{fname}.exr")
            posepath = osp.join(self.data_root, scene, "poses", f"{fname}.json")

            try:
                rgb_image = imread_cv2(impath)
                depthmap = imread_cv2(depthpath).astype(np.float32)
                depthmap *= 0.1
                finite_depths = depthmap[np.isfinite(depthmap)]
                depthmap = np.nan_to_num(depthmap, nan=0.0, posinf=finite_depths.max(), neginf=0.0)
                intrinsics, camera_pose = read_pose(posepath)
                camera_pose[:3, 3]*=0.1
            except Exception as e:
                print(f"Failed to load data for scene={scene}, index={idx}: {e}")
                raise

            images_to_process = [rgb_image]
            has_water = False

            if self.water_generator is not None and rng.random() < 0.8:
                uw_image = self.water_generator.add_water_effect(rgb_image, depthmap, water_params)
                images_to_process.append(uw_image)
                has_water = True

            processed_list, depthmap_resize, intrinsics_resize = self._crop_resize_if_necessary(
                images_to_process, depthmap, intrinsics, resolution, rng=rng, info=impath
            )
            final_rgb = processed_list[0]
            final_uw = processed_list[1] if has_water else final_rgb

            views.append(dict(
                img=final_uw,
                clean_img=final_rgb,
                depthmap=depthmap_resize,
                water_params=water_params_np if has_water else dry_params,
                camera_pose=camera_pose.astype(np.float32),
                camera_intrinsics=intrinsics_resize.astype(np.float32),
                dataset=self.dataset_label,
                label=scene,
                instance=fname,
            ))
        return views
