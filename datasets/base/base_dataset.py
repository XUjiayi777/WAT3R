from datasets.base.easy_dataset import EasyDataset
from pi3.utils.geometry import depthmap_to_absolute_camera_coordinates
import numpy as np
import os
import PIL
import pi3.utils.cropping as cropping
import torchvision.transforms as tvf
from omegaconf import OmegaConf
from .transforms import *
import pandas as pd
from .utils import *

class BaseDataset(EasyDataset):
    def __init__(
        self,
        seed=2024,
        resolution=None,
        aug_crop=False,
        aug_focal=False,
        z_far=0,
        frame_num=2,
        transform=tvf.ToTensor(),
        cache_file=None,
        save_cache=False,
        mode='train',
        cache_name=None,
        max_refetch=3,
        random_sample_thres=0.1,
        shuffle=True,
        use_sparse_depth=False,
    ):
        super().__init__()
        self.frame_num = frame_num

        self.transform = transform

        self.shuffle = shuffle

        self.use_sparse_depth = use_sparse_depth

        self._rng = np.random.default_rng(seed)
        self._set_resolutions(resolution)

        self.aug_crop = aug_crop
        self.aug_focal = aug_focal

        self.z_far = z_far

        self.dataset_label = 'BaseDataset'

        self.save_cache = save_cache
        self.cache_loaded = False
        self.cache_name = cache_name
        if cache_file is not None:
            print(f'[BaseDataset] Loading cache from {cache_file}..')
            res = self.load_cache(cache_file)
            if res:
                self.cache_loaded = True
                print(f'[BaseDataset] Cache is loaded.')

        self.mode = mode
        self.max_refetch = max_refetch

        self.random_sample_thres = random_sample_thres

    def convert_attributes(self):
        """
        Avoid memory leak caused by python list or python dict
        https://github.com/pytorch/pytorch/issues/13246
        """

        def _is_equivalent(original, converted):
            """
            Check if the converted data structure is equivalent to the original.
            """
            try:
                return original == converted
            except Exception:
                return False

        for attr_name in dir(self):
            if attr_name.startswith("__") or callable(getattr(self, attr_name)):
                continue

            attr_value = getattr(self, attr_name)

            if isinstance(attr_value, list):
                try:
                    converted_value = np.array(attr_value)

                    if _is_equivalent(attr_value, converted_value.tolist()):
                        setattr(self, attr_name, converted_value)
                    else:
                        print(f"[{self.dataset_label}] <{attr_name}> conversion may not be equivalent, skipping.", flush=True)
                except ValueError as e:
                    print(f"[{self.dataset_label}] Error converting <{attr_name}>: {e}", flush=True)

            elif isinstance(attr_value, dict):
                try:
                    converted_value = pd.Series(attr_value)
                    if _is_equivalent(attr_value, converted_value.to_dict()):
                        setattr(self, attr_name, converted_value)
                    else:
                        print(f"[{self.dataset_label}] <{attr_name}> conversion may not be equivalent, skipping.", flush=True)
                except ValueError as e:
                    print(f"[{self.dataset_label}] Error converting <{attr_name}>: {e}", flush=True)

    def _set_resolutions(self, resolutions):
        assert resolutions is not None, 'undefined resolution'
        if OmegaConf.is_config(resolutions):
            resolutions = OmegaConf.to_object(resolutions)

        self._resolutions = []
        for resolution in resolutions:
            if isinstance(resolution, int):
                width = height = resolution
            else:
                width, height = resolution
            assert isinstance(width, int), f'Bad type for {width=} {type(width)=}, should be int'
            assert isinstance(height, int), f'Bad type for {height=} {type(height)=}, should be int'
            self._resolutions.append([width, height])

        self.num_resoluions = len(self._resolutions)

    def _crop_resize_if_necessary(self, image, depthmap, intrinsics, resolution, rng=None, info=None, normal=None, far_mask=None):

        is_list = isinstance(image, list)
        images = image if is_list else [image]
        images = [PIL.Image.fromarray(img) if not isinstance(img, PIL.Image.Image) else img for img in images]

        orig_intrinsics = intrinsics.copy()
        orig_depth = depthmap.copy()

        img_first = images[0]

        W, H = img_first.size
        cx, cy = intrinsics[:2, 2].round().astype(int)
        min_margin_x, min_margin_y = min(cx, W-cx), min(cy, H-cy)
        assert min_margin_x > W/5 and min_margin_y > H/5, f'Bad principal point in view={info}'

        l, t, r, b = cx - min_margin_x, cy - min_margin_y, cx + min_margin_x, cy + min_margin_y
        crop_bbox1 = (l, t, r, b)

        img_first, depthmap, intrinsics, normal, far_mask = cropping.crop_image_depthmap(
            img_first, depthmap, intrinsics, crop_bbox1, normal=normal)

        target_resolution = np.array(resolution)
        crop_scale = None
        if self.aug_focal:
            crop_scale = self.aug_focal + (1.0 - self.aug_focal) * np.random.beta(0.5, 0.5)
            img_first, depthmap, intrinsics, normal, far_mask = cropping.center_crop_image_depthmap(
                img_first, depthmap, intrinsics, crop_scale, normal=normal, far_mask=far_mask)

        if self.aug_crop > 1:
            target_resolution += rng.integers(0, self.aug_crop)

        img_first, depthmap, intrinsics, normal, far_mask = cropping.rescale_image_depthmap(
            img_first, depthmap, intrinsics, target_resolution, normal=normal, far_mask=far_mask)

        intrinsics2 = cropping.camera_matrix_of_crop(intrinsics, img_first.size, resolution, offset_factor=0.5)
        crop_bbox2 = cropping.bbox_from_intrinsics_in_out(intrinsics, intrinsics2, resolution)

        img_first, depthmap, intrinsics2, normal, far_mask = cropping.crop_image_depthmap(
            img_first, depthmap, intrinsics, crop_bbox2, normal=normal, far_mask=far_mask)

        processed_images = [img_first]
        for img_other in images[1:]:
            img_o = img_other

            temp_intrinsics = orig_intrinsics.copy()
            temp_d_p = orig_depth.copy()
            img_o, temp_d_p, temp_intrinsics, _, _ = cropping.crop_image_depthmap(
                img_o, temp_d_p, temp_intrinsics, crop_bbox1)

            if crop_scale is not None:
                img_o, temp_d_p, temp_intrinsics, _, _ = cropping.center_crop_image_depthmap(
                    img_o, temp_d_p, temp_intrinsics, crop_scale)

            img_o, temp_d_p, temp_intrinsics, _, _ = cropping.rescale_image_depthmap(
                img_o, temp_d_p, temp_intrinsics, target_resolution)

            img_o, temp_d_p, temp_intrinsics, _, _ = cropping.crop_image_depthmap(
                img_o, temp_d_p, temp_intrinsics, crop_bbox2)

            processed_images.append(img_o)

        other = [x for x in [normal, far_mask] if x is not None]
        return (processed_images if is_list else processed_images[0]), depthmap, intrinsics2, *other

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            if len(idx) == 3:
                idx, ar_idx, frame_num = idx
                self.frame_num = frame_num
            else:
                idx, ar_idx = idx
        else:
            assert len(self._resolutions) == 1
            ar_idx = 0

        resolution = self._resolutions[ar_idx]

        error = None
        for _ in range(10):
            try:
                views = self._get_views(idx, resolution, self._rng)

                if self.shuffle:
                    self._rng.shuffle(views)

                for v, view in enumerate(views):
                    assert 'pts3d' not in view, f"pts3d should not be there, they will be computed afterwards based on intrinsics+depthmap for view {view_name(view)}"
                    view['idx'] = (idx, ar_idx, v)

                    width, height = view['img'].size
                    view['true_shape'] = np.int32((height, width))

                    assert 'camera_intrinsics' in view
                    if 'camera_pose' not in view:
                        view['camera_pose'] = np.full((4, 4), np.nan, dtype=np.float32)
                    else:
                        assert np.isfinite(view['camera_pose']).all(), f'NaN in camera pose for view {view_name(view)}'
                    assert 'pts3d' not in view
                    assert 'valid_mask' not in view
                    assert np.isfinite(view['depthmap']).all(), f'NaN in depthmap for view {view_name(view)}'
                    view['z_far'] = self.z_far
                    pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(**view)

                    view['pts3d'] = pts3d
                    view['valid_mask'] = valid_mask & np.isfinite(pts3d).all(axis=-1)

                    view['depthmap'][~view['valid_mask']] = 0.0

                    assert view['valid_mask'].sum() > 0

                    if 'normal' not in view:
                        view['normal'] = None


                for view in views:
                    view['img'] = self.transform(view['img'])
                    view['clean_img'] = self.transform(view['clean_img'])


            except Exception as e:
                views = None
                if hasattr(self, 'this_views_info'):
                    print(
                        f"Failed to load data from {self.dataset_label}-{idx} ({self.this_views_info}) for error {e}.", flush=True
                    )
                else:
                    print(
                        f"Failed to load data from {self.dataset_label}-{idx} for error {e}.", flush=True
                    )
                idx = np.random.randint(0, len(self))
                error = e

            if views is not None:
                error = None
                break

        if views is None:
            raise error

        return views

    def load_cache(self, cache_file):
        try:
            data = np.load(cache_file, allow_pickle=True).item()
            if isinstance(data, dict):
                for key, value in data.items():
                    setattr(self, key, value)
                return True
            else:
                print("Error: The npy file does not contain a dictionary.")
                return False
        except Exception as e:
            print(f"An error occurred while loading the cache: {e}")
            return False

    def _save_cache(self, keys, desc=None):
        if desc is None:
            save_path = f'data/dataset_cache/{self.dataset_label}_cache.npy'
        else:
            save_path = f'data/dataset_cache/{self.dataset_label}_{desc}_cache.npy'
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        save_dict = {}
        for key in keys:
            save_dict[key] = getattr(self, key)

        np.save(save_path, save_dict)

        print(f'Saved cache to {save_path}.', flush=True)
