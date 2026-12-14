import torch
import torch.nn as nn
from functools import partial

from .dinov2.layers import Mlp
from ..utils.geometry import homogenize_points
from .layers.pos_embed import RoPE2D, PositionGetter
from .layers.block import BlockRope
from .layers.attention import FlashAttentionRope
from .layers.transformer_head import TransformerDecoder, LinearPts3d, ContextTransformerDecoder, DPTHead, WaterHead, EncoderCleanImageHead
from .layers.camera_head import CameraHead
from .dinov2.hub.backbones import dinov2_vitl14_reg
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file

def freeze_all_params(modules):
    for module in modules:
        try:
            for n, param in module.named_parameters():
                param.requires_grad = False
        except AttributeError:
            module.requires_grad = False

class Pi3(nn.Module):
    def __init__(
            self,
            pos_type='rope100',
            decoder_size='large',
            load_vggt=True,
            freeze_encoder=True,
            freeze_decoder=False,
            freeze_clean_image_head=False,
            freeze_water_head=False,
            freeze_point_head=False,
            freeze_camera_head=False,
            use_global_points=False,
            train_conf=False,
            num_dec_blk_not_to_checkpoint=4,
            ckpt=None,
            finetune_decoder_indices=[11, 36],
        ):
        super().__init__()

        self.encoder = dinov2_vitl14_reg(pretrained=False)
        self.patch_size = 14
        del self.encoder.mask_token

        self.pos_type = pos_type if pos_type is not None else 'none'
        self.rope=None
        if self.pos_type.startswith('rope'):
            if RoPE2D is None: raise ImportError("Cannot find cuRoPE2D, please install it following the README instructions")
            freq = float(self.pos_type[len('rope'):])
            self.rope = RoPE2D(freq=freq)
            self.position_getter = PositionGetter()
        else:
            raise NotImplementedError


        if decoder_size == 'small':
            dec_embed_dim = 384
            dec_num_heads = 6
            mlp_ratio = 4
            dec_depth = 24
        elif decoder_size == 'base':
            dec_embed_dim = 768
            dec_num_heads = 12
            mlp_ratio = 4
            dec_depth = 24
        elif decoder_size == 'large':
            dec_embed_dim = 1024
            dec_num_heads = 16
            mlp_ratio = 4
            dec_depth = 36
        else:
            raise NotImplementedError
        self.decoder = nn.ModuleList([
            BlockRope(
                dim=dec_embed_dim,
                num_heads=dec_num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=True,
                proj_bias=True,
                ffn_bias=True,
                drop_path=0.0,
                norm_layer=partial(nn.LayerNorm, eps=1e-6),
                act_layer=nn.GELU,
                ffn_layer=Mlp,
                init_values=0.01,
                qk_norm=True,
                attn_class=FlashAttentionRope,
                rope=self.rope
            ) for _ in range(dec_depth)])
        self.dec_embed_dim = dec_embed_dim

        num_register_tokens = 5
        self.patch_start_idx = num_register_tokens
        self.register_token = nn.Parameter(torch.randn(1, 1, num_register_tokens, self.dec_embed_dim))
        nn.init.normal_(self.register_token, std=1e-6)

        self.point_decoder = TransformerDecoder(
            in_dim=2*self.dec_embed_dim,
            dec_embed_dim=1024,
            dec_num_heads=16,
            out_dim=1024,
            rope=self.rope,
            use_checkpoint=True
        )

        self.intermediate_layers = [4, 12, 18, 24, 30, 36]
        self.point_head = DPTHead(
            num_features=len(self.intermediate_layers),
            dim_in=1024,
            dim_out=[3],
            dim_proj=512,
            dim_upsample=[512, 256, 128, 64],
            dim_times_res_block_hidden=2,
            num_res_blocks=2,
            res_block_norm='group_norm',
            last_num_res_blocks=1,
            last_conv_channels=32,
            last_conv_size=1
        )

        self.encoder_intermediate_layers = [3, 7, 11, 15, 19, 23]
        self.clean_image_head = EncoderCleanImageHead(
            num_features=len(self.encoder_intermediate_layers),
            dim_in=1024,
            dim_proj=512,
            dim_upsample=[512, 256, 128, 64],
        )

        self.water_head = WaterHead(in_dim=2048)

        self.camera_decoder = TransformerDecoder(
            in_dim=2*self.dec_embed_dim,
            dec_embed_dim=1024,
            dec_num_heads=16,
            out_dim=512,
            rope=self.rope,
            use_checkpoint=True
        )
        self.camera_head = CameraHead(dim=512)


        self.use_global_points = use_global_points
        if use_global_points:
            self.global_points_decoder = ContextTransformerDecoder(
                in_dim=2*self.dec_embed_dim,
                dec_embed_dim=1024,
                dec_num_heads=16,
                out_dim=1024,
                rope=self.rope,
            )
            self.global_point_head = LinearPts3d(patch_size=14, dec_embed_dim=1024, output_dim=3)

        image_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        image_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        self.register_buffer("image_mean", image_mean)
        self.register_buffer("image_std", image_std)

        if load_vggt:
            vggt_weight = load_file('ckpts/VGGT-1B/model.safetensors')
            vggt_enc_weight = {k.replace('aggregator.patch_embed.', ''):vggt_weight[k] for k in list(vggt_weight.keys()) if k.startswith('aggregator.patch_embed.')}
            print("Loading vggt encoder", self.encoder.load_state_dict(vggt_enc_weight, strict=False))

            vggt_dec_weight = {k.replace('aggregator.global_blocks.', ''):vggt_weight[k] for k in list(vggt_weight.keys()) if k.startswith('aggregator.global_blocks.')}
            vggt_dec_weight1 = {}
            for k in list(vggt_dec_weight.keys()):
                idx = k.split('.')[0]
                other = k[len(idx):]
                vggt_dec_weight1[f'{int(idx)*2 + 1}{other}'] = vggt_dec_weight[k]
            vggt_dec_weight = vggt_dec_weight1

            vggt_dec_weight_frame = {k.replace('aggregator.frame_blocks.', ''):vggt_weight[k] for k in list(vggt_weight.keys()) if k.startswith('aggregator.frame_blocks.')}
            for k in list(vggt_dec_weight_frame.keys()):
                idx = k.split('.')[0]
                other = k[len(idx):]
                vggt_dec_weight[f'{int(idx)*2}{other}'] = vggt_dec_weight_frame[k]

            print("Loading vggt decoder", self.decoder.load_state_dict(vggt_dec_weight, strict=False))

        self.train_conf = train_conf
        if train_conf:
            assert ckpt is not None


            freeze_all_params([self.encoder, self.decoder])
            for param in self.point_head.output_block[2].parameters():
                param.requires_grad = True

            if use_global_points:
                freeze_all_params([self.global_points_decoder, self.global_point_head])

            print('[Train Conf] Frozen: encoder, decoder, point_head.output_block[0], camera')
            print('[Train Conf] Trainable: point_head.output_block[1]')

        else:
            if freeze_encoder:
                print('Freezing the encoder.')
                freeze_all_params([self.encoder])

            if freeze_decoder:
                print('Freezing the decoder.')
                freeze_all_params(self.decoder)
            else:
                if finetune_decoder_indices is not None:
                    freeze_all_params(self.decoder)

                    start_idx, end_idx = finetune_decoder_indices
                    print(f'[Config] Unfreezing Decoder Blocks from index {start_idx} to {end_idx} (exclusive)...')

                    total_layers = len(self.decoder)

                    for i in range(start_idx, min(end_idx, total_layers), 1):
                        block = self.decoder[i]
                        for param in block.parameters():
                            param.requires_grad = True
                        print(f'   -> Decoder Block {i} unfrozen.')

            if freeze_clean_image_head:
                print('Freezing the clean image head.')
                freeze_all_params([self.clean_image_head])

            if freeze_water_head:
                print('Freezing the water head.')
                freeze_all_params([self.water_head, self.register_token])

            if freeze_point_head:
                print('Freezing the point head.')
                freeze_all_params([self.point_decoder, self.point_head])

            if freeze_camera_head:
                print('Freezing the camera head.')
                freeze_all_params([self.camera_decoder, self.camera_head])

        self.num_dec_blk_not_to_checkpoint = num_dec_blk_not_to_checkpoint

        if ckpt is not None:
            if ckpt.endswith(".safetensors"):
                checkpoint = load_file(ckpt)
            else:
                checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)

            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]

            res = self.load_state_dict(checkpoint, strict=False)
            print(f'[Pi3] Load checkpoints from {ckpt}: {res}')

            del checkpoint
            torch.cuda.empty_cache()

    def decode(self, hidden, N, H, W):
        BN, hw, _ = hidden.shape
        B = BN // N

        final_output = []
        intermediate_features = []

        hidden = hidden.reshape(B*N, hw, -1)

        register_token = self.register_token.repeat(B, N, 1, 1).reshape(B*N, *self.register_token.shape[-2:])

        hidden = torch.cat([register_token, hidden], dim=1)
        hw = hidden.shape[1]

        if self.pos_type.startswith('rope'):
            pos = self.position_getter(B * N, H//self.patch_size, W//self.patch_size, hidden.device)

        if self.patch_start_idx > 0:
            pos = pos + 1
            pos_special = torch.zeros(B * N, self.patch_start_idx, 2).to(hidden.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)

        for i in range(len(self.decoder)):
            blk = self.decoder[i]

            if i % 2 == 0:
                pos = pos.reshape(B*N, hw, -1)
                hidden = hidden.reshape(B*N, hw, -1)
            else:
                pos = pos.reshape(B, N*hw, -1)
                hidden = hidden.reshape(B, N*hw, -1)

            if i >= self.num_dec_blk_not_to_checkpoint and self.training:
                hidden = checkpoint(blk, hidden, xpos=pos, use_reentrant=False)
            else:
                hidden = blk(hidden, xpos=pos)

            if i+1 in [len(self.decoder)-1, len(self.decoder)]:
                final_output.append(hidden.reshape(B*N, hw, -1))

            if i+1 in self.intermediate_layers:
                intermediate_features.append(hidden.reshape(B*N, hw, -1))

        return torch.cat([final_output[0], final_output[1]], dim=-1), pos.reshape(B*N, hw, -1), intermediate_features

    def forward(self, imgs):
        imgs = (imgs - self.image_mean) / self.image_std

        imgs_shape = imgs.shape
        B, N, _, H, W = imgs_shape
        patch_h, patch_w = H // 14, W // 14

        imgs = imgs.reshape(B*N, _, H, W)
        encoder_intermediate_features = self.encoder.get_intermediate_layers(
            imgs,
            n=self.encoder_intermediate_layers,
            reshape=False,
            norm=True
        )
        encoder_intermediate_features = [
            feat.reshape(B, N, *feat.shape[1:])
            for feat in encoder_intermediate_features
        ]

        hidden = encoder_intermediate_features[-1].reshape(B*N, -1, 1024)
        hidden, pos, intermediate_features = self.decode(hidden, N, H, W)

        register_feat= hidden[:, :self.patch_start_idx].mean(dim=1).float()
        point_hidden = self.point_decoder(hidden, xpos=pos)
        camera_hidden = self.camera_decoder(hidden, xpos=pos)
        if self.use_global_points:
            context = hidden.reshape(B, N, patch_h*patch_w+self.patch_start_idx, -1)[:, 0:1].repeat(1, N, 1, 1).reshape(B*N, patch_h*patch_w+self.patch_start_idx, -1)
            global_point_hidden = self.global_points_decoder(hidden, context, xpos=pos, ypos=pos)

        with torch.amp.autocast(device_type='cuda', enabled=False):
            intermediate_features = [intermediate_ft.float().reshape(B, N, *intermediate_ft.shape[1:])[:, :, self.patch_start_idx:] for intermediate_ft in intermediate_features]
            point_decoder_features = point_hidden.float().reshape(B, N, *point_hidden.shape[1:])[:, :, self.patch_start_idx:]
            intermediate_features[-1] = point_decoder_features

            point_head_outputs = self.point_head(intermediate_features, imgs_shape)
            ret =  point_head_outputs[0].permute(0, 1, 3, 4, 2)
            xy, z = ret.split([2, 1], dim=-1)
            z = torch.exp(z)
            local_points = torch.cat([xy * z, z], dim=-1)

            encoder_features_float = [feat.float() for feat in encoder_intermediate_features]
            clean_image = self.clean_image_head(encoder_features_float, imgs_shape, imgs)

            water_params = self.water_head(register_feat).reshape(B, N, 9)

            if self.train_conf:
                conf = point_head_outputs[1].permute(0, 1, 3, 4, 2)
            else:
                conf = None

            camera_hidden = camera_hidden.float()
            camera_poses = self.camera_head(camera_hidden[:, self.patch_start_idx:], patch_h, patch_w).reshape(B, N, 4, 4)

            if self.use_global_points:
                global_point_hidden = global_point_hidden.float()
                global_points = self.global_point_head([global_point_hidden[:, self.patch_start_idx:]], (H, W)).reshape(B, N, H, W, -1)
            else:
                global_points = None

            points = torch.einsum('bnij, bnhwj -> bnhwi', camera_poses, homogenize_points(local_points))[..., :3]

        return dict(
            points=points,
            local_points=local_points,
            conf=conf,
            clean_image=clean_image,
            water_params=water_params,
            camera_poses=camera_poses,
            global_points=global_points,
        )
