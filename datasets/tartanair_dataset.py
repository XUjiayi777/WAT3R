import sys
sys.path.append('.')

from datasets.base.base_dataset import BaseDataset
import os
import numpy as np
from PIL import Image
from datasets.base.transforms import *
from datasets.WaterEffect.water_effect import WaterEffectGenerator

def xyzqxqyqxqw_to_c2w(xyzqxqyqxqw):
    xyzqxqyqxqw = np.array(xyzqxqyqxqw, dtype=np.float32)
    z, x, y = xyzqxqyqxqw[:3]
    qz, qx, qy, qw = xyzqxqyqxqw[3:]
    c2w = np.eye(4)
    c2w[:3, :3] = np.array([
        [1 - 2*qy*qy - 2*qz*qz, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw, 1 - 2*qx*qx - 2*qz*qz, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx*qx - 2*qy*qy]
    ])
    c2w[:3, 3] = np.array([x, y, z])
    return c2w

class TarTanAirDataset(BaseDataset):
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
        self.dataset_label = 'TarTanAir'
        self.max_distance = max_distance
        self.data_root = data_root

        self.apply_water_effects = apply_water_effects
        self.water_generator = None

        if self.apply_water_effects:
            print("TarTanAir dataset will apply water effects")
            self.water_generator = WaterEffectGenerator()

        self.sequences = []
        for seq in os.listdir(data_root):
            seq_path = os.path.join(data_root, seq)
            if not os.path.isdir(seq_path):
                continue
            names = os.listdir(os.path.join(data_root, seq, 'Easy'))
            seq_ = [(seq, 'Easy', name) for name in names]
            self.sequences.extend(seq_)
            names = os.listdir(os.path.join(data_root, seq, 'Hard'))
            seq_ = [(seq, 'Hard', name) for name in names]
            self.sequences.extend(seq_)

        if seq_num > 0:
            self.sequences = self.sequences[:seq_num]

        self.sequences = sorted(self.sequences)

        if self.verbose:
            print(f'[{self.dataset_label}] Sequences of {self.dataset_label} dataset:', self.sequences)

        print(f'[{self.dataset_label}] Found {len(self.sequences)} unique videos in {data_root}', flush=True)

        fx = 320.0
        fy = 320.0
        cx = 320.0
        cy = 240.0


        self.intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        cache_path = os.path.join(self.data_root, 'num_imgs_cache.npy')
        if os.path.exists(cache_path):
            print(f'[{self.dataset_label}] Loading image counts from cache: {cache_path}')
            self.num_imgs = np.load(cache_path, allow_pickle=True).item()
        else:
            print(f'[{self.dataset_label}] Cache not found, scanning directories...')
            self.num_imgs = {}
            for seq in self.sequences:
                rgb_path = os.path.join(data_root, seq[0], seq[1], seq[2], 'image_left')
                self.num_imgs[seq] = len(os.listdir(rgb_path))

            np.save(cache_path, self.num_imgs)
            print(f'[{self.dataset_label}] Image counts saved to cache.')

    def __len__(self):
        return len(self.sequences)

    def _get_views(self, index, resolution, rng):
        scene = self.sequences[index]
        num_imgs = self.num_imgs[scene]

        if self.frame_num > 20 and rng.random() < self.random_sample_thres:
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

        self.this_views_info = dict(
            scene=scene,
            pairs=idxs,
        )

        cam_path = os.path.join(self.data_root, scene[0], scene[1], scene[2], 'pose_left.txt')
        caminfo = np.loadtxt(cam_path)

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
            impath = os.path.join(self.data_root, scene[0], scene[1], scene[2], 'image_left', f'{idx:06d}_left.png')
            depthpath = os.path.join(self.data_root, scene[0], scene[1], scene[2], 'depth_left', f'{idx:06d}_left_depth.npy')

            camera_pose = np.array(xyzqxqyqxqw_to_c2w(caminfo[idx]), dtype=np.float32)

            rgb_image = np.array(Image.open(impath))
            depthmap = np.load(depthpath)

            images_to_process = [rgb_image]
            has_water = False

            if self.water_generator is not None and rng.random() < 0.8:
                uw_image = self.water_generator.add_water_effect(rgb_image, depthmap, water_params)
                images_to_process.append(uw_image)
                has_water = True

            depthmap[depthmap > 80] = -1
            processed_list, depthmap_resize, intrinsics_resize = self._crop_resize_if_necessary(
                images_to_process, depthmap, self.intrinsics, resolution, rng=rng, info=impath
            )
            final_rgb = processed_list[0]
            final_uw = processed_list[1] if has_water else final_rgb

            views.append(dict(
                img=final_uw,
                clean_img=final_rgb,
                depthmap=depthmap_resize,
                water_params=water_params_np if has_water else dry_params,
                camera_pose=camera_pose,
                camera_intrinsics=intrinsics_resize.astype(np.float32),
                dataset=self.dataset_label,
                label=f'{scene[0]}_{scene[1]}_{scene[2]}',
                instance=str(idx),
            ))
        return views
