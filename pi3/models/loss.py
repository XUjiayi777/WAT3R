import torch
import torch.nn.functional as F
import torch.nn as nn
import math

from ..utils.geometry import homogenize_points, se3_inverse, depth_edge
from ..utils.alignment import align_points_scale

from datasets import __HIGH_QUALITY_DATASETS__, __MIDDLE_QUALITY_DATASETS__

from transformers import SegformerForSemanticSegmentation
import piq
from torchvision.models import vgg19
import scipy.io
import subprocess

from ..utils.paths import WEIGHTS_DIR


class PointLoss(nn.Module):
    def __init__(self, local_align_res=4096, train_conf=False, expected_dist_thresh=0.02):
        super().__init__()
        self.local_align_res = local_align_res
        self.criteria_local = nn.L1Loss(reduction='none')

        self.train_conf = train_conf
        if self.train_conf:
            self.prepare_segformer()
            self.conf_loss_fn = torch.nn.BCEWithLogitsLoss()
            self.expected_dist_thresh = expected_dist_thresh

    def prepare_segformer(self):
        self.segformer = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
        self.segformer = self.segformer.cuda()

    def predict_sky_mask(self, imgs):
        with torch.no_grad():
            B, N, _, H, W = imgs.shape
            logits = self.segformer(imgs.reshape(B*N, 3, H, W).float()).logits
            upsampled_logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
            pred_seg = upsampled_logits.argmax(dim=1)
            sky_mask = (pred_seg == 2).reshape(B, N, H, W)
        return sky_mask

    def prepare_ROE(self, pts, mask, target_size=4096):
        B, N, H, W, C = pts.shape
        output = []

        for i in range(B):
            valid_pts = pts[i][mask[i]]

            if valid_pts.shape[0] > 0:
                valid_pts = valid_pts.permute(1, 0).unsqueeze(0)
                valid_pts = F.interpolate(valid_pts, size=target_size, mode='nearest')
                valid_pts = valid_pts.squeeze(0).permute(1, 0)
            else:
                valid_pts = torch.ones((target_size, C), device=valid_pts.device)

            output.append(valid_pts)

        return torch.stack(output, dim=0)

    def normal_loss(self, points, gt_points, mask):
        not_edge = ~depth_edge(gt_points[..., 2], rtol=0.03)
        mask = torch.logical_and(mask, not_edge)

        leftup, rightup, leftdown, rightdown = points[..., :-1, :-1, :], points[..., :-1, 1:, :], points[..., 1:, :-1, :], points[..., 1:, 1:, :]
        upxleft = torch.cross(rightup - rightdown, leftdown - rightdown, dim=-1)
        leftxdown = torch.cross(leftup - rightup, rightdown - rightup, dim=-1)
        downxright = torch.cross(leftdown - leftup, rightup - leftup, dim=-1)
        rightxup = torch.cross(rightdown - leftdown, leftup - leftdown, dim=-1)

        gt_leftup, gt_rightup, gt_leftdown, gt_rightdown = gt_points[..., :-1, :-1, :], gt_points[..., :-1, 1:, :], gt_points[..., 1:, :-1, :], gt_points[..., 1:, 1:, :]
        gt_upxleft = torch.cross(gt_rightup - gt_rightdown, gt_leftdown - gt_rightdown, dim=-1)
        gt_leftxdown = torch.cross(gt_leftup - gt_rightup, gt_rightdown - gt_rightup, dim=-1)
        gt_downxright = torch.cross(gt_leftdown - gt_leftup, gt_rightup - gt_leftup, dim=-1)
        gt_rightxup = torch.cross(gt_rightdown - gt_leftdown, gt_leftup - gt_leftdown, dim=-1)

        mask_leftup, mask_rightup, mask_leftdown, mask_rightdown = mask[..., :-1, :-1], mask[..., :-1, 1:], mask[..., 1:, :-1], mask[..., 1:, 1:]
        mask_upxleft = mask_rightup & mask_leftdown & mask_rightdown
        mask_leftxdown = mask_leftup & mask_rightdown & mask_rightup
        mask_downxright = mask_leftdown & mask_rightup & mask_leftup
        mask_rightxup = mask_rightdown & mask_leftup & mask_leftdown

        MIN_ANGLE, MAX_ANGLE, BETA_RAD = math.radians(1), math.radians(90), math.radians(3)

        def normal_error(predicted, target, valid):
            sine = torch.linalg.vector_norm(torch.linalg.cross(predicted, target), dim=-1)
            cosine = (predicted * target).sum(-1)
            angle = torch.atan2(sine + 1e-12, cosine).clamp(MIN_ANGLE, MAX_ANGLE)
            return valid * F.smooth_l1_loss(angle, torch.zeros_like(angle), reduction="none", beta=BETA_RAD)

        loss = (
            normal_error(upxleft, gt_upxleft, mask_upxleft)
            + normal_error(leftxdown, gt_leftxdown, mask_leftxdown)
            + normal_error(downxright, gt_downxright, mask_downxright)
            + normal_error(rightxup, gt_rightxup, mask_rightxup)
        )

        loss = loss.mean() / (4 * max(points.shape[-3:-1]))

        return loss

    def forward(self, pred, gt):
        pred_local_pts = pred['local_points']
        gt_local_pts = gt['local_points']
        valid_masks = gt['valid_masks']
        details = dict()
        final_loss = 0.0

        B, N, H, W, _ = pred_local_pts.shape

        weights_ = gt_local_pts[..., 2]
        spatial_dims = (-2, -1)
        valid_fraction = valid_masks.to(weights_.dtype).mean(spatial_dims, keepdim=True)
        mean_depth = (weights_ * valid_masks).mean(spatial_dims, keepdim=True) / (valid_fraction + 1e-7)
        weights_ = weights_.clamp_min(0.1 * mean_depth)
        weights_ = 1 / (weights_ + 1e-6)

        with torch.no_grad():
            xyz_pred_local = self.prepare_ROE(pred_local_pts.reshape(B, N, H, W, 3), valid_masks.reshape(B, N, H, W), target_size=self.local_align_res).contiguous()
            xyz_gt_local = self.prepare_ROE(gt_local_pts.reshape(B, N, H, W, 3), valid_masks.reshape(B, N, H, W), target_size=self.local_align_res).contiguous()
            xyz_weights_local = self.prepare_ROE((weights_[..., None]).reshape(B, N, H, W, 1), valid_masks.reshape(B, N, H, W), target_size=self.local_align_res).contiguous()[:, :, 0]

            S_opt_local = align_points_scale(xyz_pred_local, xyz_gt_local, xyz_weights_local)
            S_opt_local[S_opt_local <= 0] *= -1

        aligned_local_pts = S_opt_local.view(B, 1, 1, 1, 1) * pred_local_pts

        local_pts_loss = self.criteria_local(aligned_local_pts[valid_masks].float(), gt_local_pts[valid_masks].float()) * weights_[valid_masks].float()[..., None]

        if self.train_conf:
            pred_conf = pred['conf']

            valid = local_pts_loss.detach().mean(-1, keepdims=True) < self.expected_dist_thresh
            local_conf_loss = self.conf_loss_fn(pred_conf[valid_masks], valid.float())

            sky_mask = self.predict_sky_mask(gt['imgs'])
            sky_mask[valid_masks] = False
            if sky_mask.sum() == 0:
                sky_mask_loss = 0.0 * aligned_local_pts.mean()
            else:
                sky_mask_loss = self.conf_loss_fn(pred_conf[sky_mask], torch.zeros_like(pred_conf[sky_mask]))

            final_loss += 0.05 * (local_conf_loss + sky_mask_loss)
            details['local_conf_loss'] = (local_conf_loss + sky_mask_loss)

        final_loss += local_pts_loss.mean()
        details['local_pts_loss'] = local_pts_loss.mean()

        normal_batch_id = []
        if 'dataset_names' in gt.keys():
            normal_batch_id = [i for i in range(len(gt['dataset_names'])) if gt['dataset_names'][i] in __HIGH_QUALITY_DATASETS__ + __MIDDLE_QUALITY_DATASETS__]
        if len(normal_batch_id) == 0:
            normal_loss =  0.0 * aligned_local_pts.mean()
        else:
            normal_loss = self.normal_loss(aligned_local_pts[normal_batch_id], gt_local_pts[normal_batch_id], valid_masks[normal_batch_id])
            final_loss += normal_loss.mean()
        details['normal_loss'] = normal_loss.mean()

        if 'global_points' in pred and pred['global_points'] is not None:
            gt_pts = gt['global_points']

            pred_global_pts = pred['global_points'] * S_opt_local.view(B, 1, 1, 1, 1)
            global_pts_loss = self.criteria_local(pred_global_pts[valid_masks].float(), gt_pts[valid_masks].float()) * weights_[valid_masks].float()[..., None]

            final_loss += global_pts_loss.mean()
            details['global_pts_loss'] = global_pts_loss.mean()

        return final_loss, details, S_opt_local

class CameraLoss(nn.Module):
    def __init__(self, alpha=100):
        super().__init__()
        self.alpha = alpha

    def rot_ang_loss(self, R, Rgt, eps=1e-6):
        """
        Args:
            R: estimated rotation matrix [B, 3, 3]
            Rgt: ground-truth rotation matrix [B, 3, 3]
        Returns:
            R_err: rotation angular error
        """
        residual = torch.matmul(R.transpose(1, 2), Rgt)
        trace = torch.diagonal(residual, dim1=-2, dim2=-1).sum(-1)
        cosine = (trace - 1) / 2
        R_err = torch.acos(torch.clamp(cosine, -1.0 + eps, 1.0 - eps))
        return R_err.mean()

    def forward(self, pred_pose, gt_pose, scale):
        B, N, _, _ = pred_pose.shape

        pred_pose_align = pred_pose.clone()
        pred_pose_align[..., :3, 3] *=  scale.view(B, 1, 1)

        pred_w2c = se3_inverse(pred_pose_align)
        gt_w2c = se3_inverse(gt_pose)

        pred_w2c_exp = pred_w2c.unsqueeze(2)
        pred_pose_exp = pred_pose_align.unsqueeze(1)

        gt_w2c_exp = gt_w2c.unsqueeze(2)
        gt_pose_exp = gt_pose.unsqueeze(1)

        pred_rel_all = torch.matmul(pred_w2c_exp, pred_pose_exp)
        gt_rel_all = torch.matmul(gt_w2c_exp, gt_pose_exp)

        mask = ~torch.eye(N, dtype=torch.bool, device=pred_pose.device)

        t_pred = pred_rel_all[..., :3, 3][:, mask, ...]
        R_pred = pred_rel_all[..., :3, :3][:, mask, ...]

        t_gt = gt_rel_all[..., :3, 3][:, mask, ...]
        R_gt = gt_rel_all[..., :3, :3][:, mask, ...]

        trans_loss = F.huber_loss(t_pred, t_gt, reduction='mean', delta=0.1)

        rot_loss = self.rot_ang_loss(
            R_pred.reshape(-1, 3, 3),
            R_gt.reshape(-1, 3, 3)
        )

        total_loss = self.alpha * trans_loss + rot_loss

        return total_loss, dict(trans_loss=trans_loss, rot_loss=rot_loss)

class PerceptualLoss(nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.device = device
        self.vgg = self._build_vgg()
        self._load_weights()
        self._setup_feature_blocks()

    def _build_vgg(self):
        """Create VGG model with average pooling instead of max pooling."""
        model = vgg19()
        for i, layer in enumerate(model.features):
            if isinstance(layer, nn.MaxPool2d):
                model.features[i] = nn.AvgPool2d(kernel_size=2, stride=2)

        return model.to(self.device).eval()

    def _load_weights(self):
        """Load pre-trained VGG weights. """
        weight_file = WEIGHTS_DIR / "imagenet-vgg-verydeep-19.mat"
        weight_file.parent.mkdir(exist_ok=True, parents=True)

        distributed = torch.distributed.is_initialized()
        if not distributed or torch.distributed.get_rank() == 0:
            if not weight_file.exists():
                url = f"https://www.vlfeat.org/matconvnet/models/{weight_file.name}"
                subprocess.run(["wget", "-c", url, "-O", weight_file], check=True)
        if distributed:
            torch.distributed.barrier()

        vgg_data = scipy.io.loadmat(weight_file)
        vgg_layers = vgg_data["layers"][0]

        layer_indices = [0, 2, 5, 7, 10, 12, 14, 16, 19, 21, 23, 25, 28, 30, 32, 34]
        filter_sizes = [64, 64, 128, 128, 256, 256, 256, 256, 512, 512, 512, 512, 512, 512, 512, 512]

        with torch.no_grad():
            for i, layer_idx in enumerate(layer_indices):
                weights = torch.from_numpy(vgg_layers[layer_idx][0][0][2][0][0]).permute(3, 2, 0, 1)
                self.vgg.features[layer_idx].weight = nn.Parameter(weights, requires_grad=False)

                biases = torch.from_numpy(vgg_layers[layer_idx][0][0][2][0][1]).view(filter_sizes[i])
                self.vgg.features[layer_idx].bias = nn.Parameter(biases, requires_grad=False)

    def _setup_feature_blocks(self):
        """Create feature extraction blocks at different network depths."""
        output_indices = [0, 4, 9, 14, 23, 32]
        self.blocks = nn.ModuleList()

        for i in range(len(output_indices) - 1):
            block = nn.Sequential(*list(self.vgg.features[output_indices[i]:output_indices[i+1]]))
            self.blocks.append(block.to(self.device).eval())

        for param in self.vgg.parameters():
            param.requires_grad = False

    def _extract_features(self, x):
        """Extract features from each block."""
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)
        return features

    def _preprocess_images(self, images):
        """Convert images to VGG input format."""
        mean = torch.tensor([123.6800, 116.7790, 103.9390]).reshape(1, 3, 1, 1).to(images.device)
        return images * 255.0 - mean

    @staticmethod
    def _compute_error(real, fake):
        return torch.mean(torch.abs(real - fake))

    def forward(self, pred_img, target_img):
        """Compute perceptual loss between prediction and target."""
        pred_img_p = self._preprocess_images(pred_img)

        with torch.no_grad():
            target_img_p = self._preprocess_images(target_img)
            target_features = self._extract_features(target_img_p)
        pred_features = self._extract_features(pred_img_p)

        e0 = self._compute_error(target_img_p, pred_img_p)

        e1 = self._compute_error(target_features[0], pred_features[0]) / 2.6
        e2 = self._compute_error(target_features[1], pred_features[1]) / 4.8
        e3 = self._compute_error(target_features[2], pred_features[2]) / 3.7
        e4 = self._compute_error(target_features[3], pred_features[3]) / 5.6
        e5 = self._compute_error(target_features[4], pred_features[4]) / 1.5

        total_loss = (e0 + e1 + e2 + e3 + e4 + e5) / 255.0

        return total_loss

class WaterLoss(nn.Module):
    def __init__(self, w_j, w_l1, w_perceptual, w_ssim, w_i, w_wp, w_smooth=5.0, w_j_tv=0.05):
        super().__init__()
        self.w_j = w_j
        self.w_l1 = w_l1
        self.w_perceptual = w_perceptual
        self.w_ssim = w_ssim
        self.w_i = w_i
        self.w_wp = w_wp

        self.perceptual_loss_module = self._init_frozen_module(PerceptualLoss())

    def _init_frozen_module(self, module):
        module.eval()
        for param in module.parameters():
            param.requires_grad = False
        return module

    def masked_l1_loss(self, pred, target, mask):
        loss = F.l1_loss(pred, target, reduction='none')
        return (loss * mask).sum() / (mask.sum() * pred.shape[1] + 1e-8)

    def masked_gradient_loss(self, pred, target, mask):
        pred_grad_x = pred[:, :, :, :-1] - pred[:, :, :, 1:]
        pred_grad_y = pred[:, :, :-1, :] - pred[:, :, 1:, :]
        target_grad_x = target[:, :, :, :-1] - target[:, :, :, 1:]
        target_grad_y = target[:, :, :-1, :] - target[:, :, 1:, :]

        mask_x = mask[:, :, :, :-1] * mask[:, :, :, 1:]
        mask_y = mask[:, :, :-1, :] * mask[:, :, 1:, :]

        loss_x = (torch.abs(pred_grad_x - target_grad_x) * mask_x).sum() / (mask_x.sum() * pred.shape[1] + 1e-8)
        loss_y = (torch.abs(pred_grad_y - target_grad_y) * mask_y).sum() / (mask_y.sum() * pred.shape[1] + 1e-8)
        return loss_x + loss_y

    def forward(self, pred, gt):
        B, N, H, W = gt['valid_masks'].shape
        BN = B * N
        mask = gt['valid_masks'].reshape(BN, 1, H, W).float()

        j_pred = pred['clean_image'].reshape(BN, -1, H, W)
        i_gt = gt['imgs'].reshape(BN, -1, H, W)
        j_gt = gt['clean_imgs'].reshape(BN, -1, H, W)

        self.perceptual_loss_module.to(j_pred.device)

        d_norm_pred = pred['local_points'][..., 2:3]
        d_phys = (d_norm_pred * gt['norm_factor'].view(B, 1, 1, 1, 1)).reshape(BN, 1, H, W)

        wp_pred = pred['water_params']
        b_attn = wp_pred[..., 0:3].reshape(BN, 3, 1, 1)
        b_scat = wp_pred[..., 3:6].reshape(BN, 3, 1, 1)
        a_back = wp_pred[..., 6:9].reshape(BN, 3, 1, 1)

        l1_loss_j = self.masked_l1_loss(j_pred, j_gt, mask)
        grad_loss_j = self.masked_gradient_loss(j_pred, j_gt, mask)

        j_pred_masked = j_pred * mask + j_gt * (1 - mask)
        ssim_loss_j = 1 - piq.ssim(j_pred_masked, j_gt, data_range=1.0)
        perceptual_loss_j = self.perceptual_loss_module(j_pred_masked, j_gt)

        loss_j = self.w_l1 * l1_loss_j + self.w_perceptual * perceptual_loss_j + \
                 self.w_ssim * ssim_loss_j + 0.1 * grad_loss_j

        trans = torch.exp(-b_attn * d_phys)
        light = a_back * (1 - torch.exp(-b_scat * d_phys))
        i_recon = j_pred * trans + light
        i_recon_clamped = i_recon.clamp(0.0, 1.0)

        l1_loss_recon = self.masked_l1_loss(i_recon_clamped, i_gt, mask)
        grad_loss_recon = self.masked_gradient_loss(i_recon_clamped, i_gt, mask)

        i_recon_masked = i_recon_clamped * mask + i_gt * (1 - mask)
        ssim_loss_recon = 1 - piq.ssim(i_recon_masked, i_gt, data_range=1.0)
        perceptual_loss_recon = self.perceptual_loss_module(i_recon_masked, i_gt)

        loss_recon = self.w_l1 * l1_loss_recon + self.w_perceptual * perceptual_loss_recon + \
                     self.w_ssim * ssim_loss_recon + 0.1 * grad_loss_recon

        loss_water_params = F.mse_loss(wp_pred, gt['water_params'])

        total_water_loss = (self.w_j * loss_j +
                            self.w_i * loss_recon +
                            self.w_wp * loss_water_params)

        return total_water_loss, dict(
            water_loss=total_water_loss,
            loss_j=loss_j,
            loss_i_recon=loss_recon,
            loss_water_params=loss_water_params
        )

class Pi3Loss(nn.Module):
    def __init__(
        self,
        water_loss_params,
        train_conf=False,
        loss_weights=None,
    ):
        super().__init__()

        if loss_weights is None:
            loss_weights = {'point_loss': 1.0, 'camera_loss': 0.1, 'water_loss': 1.0}
        self.w_point = loss_weights.get('point_loss', 0.0)
        self.w_camera = loss_weights.get('camera_loss', 0.0)
        self.w_water = loss_weights.get('water_loss', 0.0)

        self.point_loss = PointLoss(train_conf=train_conf)
        self.camera_loss = CameraLoss()
        self.water_loss = WaterLoss(**water_loss_params)

    def prepare_gt(self, gt):
        water_params = torch.stack([view['water_params'] for view in gt], dim=1)
        gt_pts = torch.stack([view['pts3d'] for view in gt], dim=1)
        masks = torch.stack([view['valid_mask'] for view in gt], dim=1)
        poses = torch.stack([view['camera_pose'] for view in gt], dim=1)

        B, N, H, W, _ = gt_pts.shape

        w2c_target = se3_inverse(poses[:, 0])
        gt_pts = torch.einsum('bij, bnhwj -> bnhwi', w2c_target, homogenize_points(gt_pts))[..., :3]
        poses = torch.einsum('bij, bnjk -> bnik', w2c_target, poses)

        counts = masks.sum(dim=(1, 2, 3))
        distances = gt_pts.masked_fill(~masks[..., None], 0).norm(dim=-1)
        scale = distances.sum(dim=(1, 2, 3)) / counts.clamp_min(1)
        norm_factor = torch.where(scale > 0, scale, torch.ones_like(scale))
        gt_pts = gt_pts / norm_factor[:, None, None, None, None]
        poses[..., :3, 3] /= norm_factor[:, None, None]

        extrinsics = se3_inverse(poses)
        gt_local_pts = torch.einsum('bnij, bnhwj -> bnhwi', extrinsics, homogenize_points(gt_pts))[..., :3]

        dataset_names = gt[0]['dataset']
        seq_name = gt[0]['label']

        return dict(
            water_params=water_params,
            imgs = torch.stack([view['img'] for view in gt], dim=1),
            clean_imgs = torch.stack([view['clean_img'] for view in gt], dim=1),
            norm_factor=norm_factor,
            global_points=gt_pts,
            local_points=gt_local_pts,
            valid_masks=masks,
            camera_poses=poses,
            dataset_names=dataset_names,
            seq_name=seq_name,
            idx=[case['instance'] for case in gt],
        )

    def normalize_pred(self, pred, gt):
        local_points = pred['local_points']
        camera_poses = pred['camera_poses']
        B, N, H, W, _ = local_points.shape
        masks = gt['valid_masks']

        all_pts = local_points.clone()
        all_pts[~masks] = 0
        all_pts = all_pts.reshape(B, N, -1, 3)
        all_dis = all_pts.norm(dim=-1)
        norm_factor = all_dis.sum(dim=[-1, -2]) / (masks.float().sum(dim=[-1, -2, -3]) + 1e-8)
        norm_factor = torch.where(norm_factor > 0, norm_factor, torch.ones_like(norm_factor))
        local_points = local_points / norm_factor[..., None, None, None, None]

        if 'global_points' in pred and pred['global_points'] is not None:
            pred['global_points'] /= norm_factor[..., None, None, None, None]

        camera_poses_normalized = camera_poses.clone()
        camera_poses_normalized[..., :3, 3] /= norm_factor.view(B, 1, 1)

        pred['local_points'] = local_points
        pred['camera_poses'] = camera_poses_normalized

        return pred

    def forward(self, pred, gt_raw, mode='train'):

        gt = self.prepare_gt(gt_raw)
        pred = self.normalize_pred(pred, gt)

        B, S, H, W, _ = pred['local_points'].shape

        final_loss = 0.0
        details = dict()

        water_loss, water_loss_details = self.water_loss(pred, gt)
        final_loss += water_loss * self.w_water
        details.update(water_loss_details)

        point_loss, point_loss_details, scale = self.point_loss(pred, gt)
        final_loss += point_loss * self.w_point
        details.update(point_loss_details)

        if S > 1:
            camera_loss, camera_loss_details = self.camera_loss(pred['camera_poses'], gt['camera_poses'], scale)
            final_loss += camera_loss * self.w_camera
            details.update(camera_loss_details)

        if mode == 'test':
            return final_loss, details, gt
        else:
            return final_loss, details
