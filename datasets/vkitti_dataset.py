import sys
sys.path.append('.')

from datasets.base.base_dataset import BaseDataset
import os
import numpy as np
import os.path as osp
from datasets.base.transforms import *
import glob
from datasets.WaterEffect.water_effect import WaterEffectGenerator

def world2cam_to_cam2world(T_wc):
    R = T_wc[:3, :3]
    t = T_wc[:3, 3]
    R_inv = R.T
    t_inv = -R_inv @ t
    T_cw = np.eye(4)
    T_cw[:3, :3] = R_inv
    T_cw[:3, 3] = t_inv
    return T_cw

class VkittiDataset(BaseDataset):
    def __init__(
        self,
        data_root=None,
        verbose=False,
        max_distance=24,
        seq_num=-1,
        apply_water_effects=False,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.verbose = verbose
        self.dataset_label = 'VirtualKitti'
        self.max_distance = max_distance
        self.data_root = data_root

        self.apply_water_effects = apply_water_effects
        self.water_generator = None

        if self.apply_water_effects:
            print("VKitti dataset will apply water effects")
            self.water_generator = WaterEffectGenerator()

        txt_path = osp.join(self.data_root, "sequence_list.txt")
        if osp.exists(txt_path):
            with open(txt_path, 'r') as f:
                sequence_list = [line.strip() for line in f.readlines()]
        else:
            sequence_list = glob.glob(osp.join(self.data_root, "*/*/*/rgb/*"))
            sequence_list = [file_path.split(self.data_root)[-1].lstrip('/') for file_path in sequence_list]
            sequence_list = sorted(sequence_list)
            with open(txt_path, 'w') as f:
                f.write('\n'.join(sequence_list))
        self.sequences = sequence_list

        if seq_num > 0:
            self.sequences = self.sequences[:seq_num]

        self.sequences = sorted(self.sequences)

        if self.verbose:
            print(f'[{self.dataset_label}] Sequences of {self.dataset_label} dataset:', self.sequences)

        print(f'[{self.dataset_label}] Found {len(self.sequences)} unique videos in {data_root}', flush=True)

        cache_path = os.path.join(self.data_root, 'num_imgs_cache.npy')
        if os.path.exists(cache_path):
            print(f'[{self.dataset_label}] Loading image counts from cache: {cache_path}')
            self.num_imgs = np.load(cache_path, allow_pickle=True).item()
        else:
            print(f'[{self.dataset_label}] Cache not found, scanning directories...')
            self.num_imgs = {}
            for rgb_path in self.sequences:
                dir_path = os.path.join(self.data_root, rgb_path)
                self.num_imgs[rgb_path] = len(os.listdir(dir_path))

            np.save(cache_path, self.num_imgs)
            print(f'[{self.dataset_label}] Image counts saved to cache.')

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

        camera_id = int(scene[-1])
        ext_path = osp.join(self.data_root, "/".join(scene.split("/")[:2]), "extrinsic.txt")
        camera_parameters = np.loadtxt(ext_path, delimiter=" ", skiprows=1)
        camera_parameters = camera_parameters[camera_parameters[:, 1] == camera_id]

        int_path = osp.join(self.data_root, "/".join(scene.split("/")[:2]), "intrinsic.txt")
        camera_intrinsic = np.loadtxt(int_path, delimiter=" ", skiprows=1)
        camera_intrinsic = camera_intrinsic[camera_intrinsic[:, 1] == camera_id]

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
            impath = osp.join(self.data_root, scene, f"rgb_{idx:05d}.jpg")
            depthpath = osp.join(self.data_root, scene, f"depth_{idx:05d}.png").replace("/rgb", "/depth")

            img = cv2.imread(impath)
            rgb_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            depthmap = cv2.imread(depthpath, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
            depthmap = depthmap / 100

            assert rgb_image.shape[:2] == depthmap.shape

            camera_pose_w2c = camera_parameters[idx][2:].reshape(4, 4)
            camera_pose = world2cam_to_cam2world(camera_pose_w2c)

            intrinsics = np.eye(3)
            intrinsics[0, 0] = camera_intrinsic[idx][-4]
            intrinsics[1, 1] = camera_intrinsic[idx][-3]
            intrinsics[0, 2] = camera_intrinsic[idx][-2]
            intrinsics[1, 2] = camera_intrinsic[idx][-1]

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
                label=scene.replace("/", "_"),
                instance=str(idx),
            ))
        return views
